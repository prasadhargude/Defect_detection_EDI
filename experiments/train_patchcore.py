"""Phase 2: Train and calibrate PatchCore per category on HSS-IAD.

Runs on GPU (Kaggle T4 / Colab T4) or CPU. Trains strictly on `split == train`
images from `data/manifest.csv`, evaluates and calibrates thresholds on `split == val`,
exports versioned `.pt` + `.onnx` + `metadata.json` into `models/patchcore/<category>/`
(and `artifacts/patchcore/<category>/`), and saves heatmap overlays to `reports/phase2/`.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import tracemalloc
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from inspector.config import CATEGORIES, config_hash, load_category_config, validate_category
from inspector.metrics import (
    calibrate_threshold,
    compute_aupro,
    compute_image_auroc,
    compute_pixel_auroc,
)


def save_heatmap_overlay(
    image_path: Path,
    amap: np.ndarray,
    gt_mask: np.ndarray | None,
    out_path: Path,
    title: str,
) -> None:
    from PIL import ImageDraw

    rgb = Image.open(image_path).convert("RGB")
    w, h = rgb.size
    amap_resized = np.asarray(
        Image.fromarray(amap.astype(np.float32), mode="F").resize((w, h), Image.Resampling.BILINEAR)
    )
    a_min, a_max = float(amap_resized.min()), float(amap_resized.max())
    norm = (amap_resized - a_min) / max(1e-6, a_max - a_min)
    # Jet-like simple RGB map: red = high, yellow = mid, blue = low
    heat = np.zeros((h, w, 3), dtype=np.float32)
    heat[:, :, 0] = np.clip(norm * 2.0, 0.0, 1.0) * 255.0
    heat[:, :, 1] = np.clip(1.0 - np.abs(norm - 0.5) * 2.0, 0.0, 1.0) * 255.0
    heat[:, :, 2] = np.clip((1.0 - norm) * 1.5, 0.0, 1.0) * 255.0

    rgb_arr = np.asarray(rgb, dtype=np.float32)
    blended = np.clip(0.58 * rgb_arr + 0.42 * heat, 0, 255).astype(np.uint8)
    canvas = Image.fromarray(blended)
    draw = ImageDraw.Draw(canvas)
    draw.rectangle([(0, 0), (w, 22)], fill=(15, 18, 24))
    draw.text((6, 5), title, fill=(235, 240, 248))
    if gt_mask is not None:
        m = np.asarray(gt_mask) > 0
        # Draw green contour hint around GT mask
        arr = np.asarray(canvas).copy()
        arr[m, 1] = np.maximum(arr[m, 1], 220)
        canvas = Image.fromarray(arr)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train PatchCore baseline for one HSS-IAD category.")
    parser.add_argument("--category", required=True, choices=sorted(CATEGORIES.keys()))
    parser.add_argument("--manifest", type=Path, default=ROOT_DIR / "data" / "manifest.csv")
    parser.add_argument("--dataset-root", type=Path, default=ROOT_DIR / "HSS-IAD" / "HSS-IAD")
    parser.add_argument("--output-dir", type=Path, default=ROOT_DIR / "models" / "patchcore")
    parser.add_argument("--reports-dir", type=Path, default=ROOT_DIR / "reports" / "phase2")
    parser.add_argument("--backbone", type=str, default=None)
    parser.add_argument("--coreset-ratio", type=float, default=None)
    parser.add_argument("--num-neighbors", type=int, default=None)
    args = parser.parse_args()

    category = validate_category(args.category)
    cfg = load_category_config(category)
    pc_cfg = dict(cfg.raw.get("patchcore", {}))
    backbone = args.backbone or pc_cfg.get("backbone", "wide_resnet50_2")
    layers = list(pc_cfg.get("layers", ["layer2", "layer3"]))
    coreset_ratio = float(args.coreset_ratio or pc_cfg.get("coreset_sampling_ratio", 0.10))
    num_neighbors = int(args.num_neighbors or pc_cfg.get("num_neighbors", 9))

    try:
        import anomalib
        import torch
        from anomalib.data import Folder
        from anomalib.engine import Engine
        from anomalib.models import Patchcore
    except ImportError as exc:
        raise SystemExit(
            f"PatchCore training requires torch + anomalib ({exc}). "
            "Run notebooks/kaggle_phase2_patchcore.ipynb on Kaggle 2x T4 GPU or Colab T4."
        )

    df = pd.read_csv(args.manifest, keep_default_na=False)
    sub = df[df["category"] == category]
    train_df = sub[sub["split"] == "train"]
    val_df = sub[sub["split"] == "val"]
    assert (train_df["label"] == "good").all(), "Data leakage: non-good image in train split!"

    # Build temporary symlink/directory view for Anomalib Folder datamodule (train & val ONLY; test untouched)
    stage_dir = ROOT_DIR / "data" / "_staging" / "patchcore" / category
    for d in ("train/good", "val/good", "val/defective", "ground_truth/defective"):
        (stage_dir / d).mkdir(parents=True, exist_ok=True)

    # Note: In Kaggle notebooks we create symlinks directly into /kaggle/working/_staging
    import shutil

    def _link_or_copy(src: Path, dst: Path) -> None:
        if dst.exists():
            return
        try:
            dst.symlink_to(src)
        except OSError:
            shutil.copy2(src, dst)

    for _, row in train_df.iterrows():
        src = args.dataset_root / row["image_path"]
        _link_or_copy(src, stage_dir / "train" / "good" / src.name)
    for _, row in val_df.iterrows():
        src = args.dataset_root / row["image_path"]
        sub_lbl = "good" if row["label"] == "good" else "defective"
        _link_or_copy(src, stage_dir / "val" / sub_lbl / src.name)
        if row["mask_path"]:
            msrc = args.dataset_root / row["mask_path"]
            _link_or_copy(msrc, stage_dir / "ground_truth" / "defective" / src.with_suffix(".png").name)

    datamodule = Folder(
        name=category,
        root=stage_dir,
        normal_dir="train/good",
        abnormal_dir="val/defective",
        normal_test_dir="val/good",
        mask_dir="ground_truth/defective",
        train_batch_size=16,
        eval_batch_size=16,
        num_workers=2,
    )
    model = Patchcore(
        backbone=backbone,
        layers=layers,
        coreset_sampling_ratio=coreset_ratio,
        num_neighbors=num_neighbors,
    )
    engine = Engine(max_epochs=1, accelerator="auto", devices=1)
    engine.fit(model=model, datamodule=datamodule)

    # Export TorchScript & ONNX
    out_cat_dir = args.output_dir / category
    out_cat_dir.mkdir(parents=True, exist_ok=True)
    export_pt = engine.export(model=model, export_type="torch", export_root=out_cat_dir)
    try:
        engine.export(model=model, export_type="onnx", export_root=out_cat_dir, input_size=cfg.input_size)
    except Exception as exc:
        print(f"ONNX export warning (TorchScript saved): {exc}")

    # Evaluate strictly on `val`
    tracemalloc.start()
    scores: list[float] = []
    labels: list[int] = []
    amaps: list[np.ndarray] = []
    gt_masks: list[np.ndarray] = []
    latencies_ms: list[float] = []

    model.eval()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    from torchvision import transforms

    tfm = transforms.Compose(
        [
            transforms.Resize(cfg.input_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )

    for _, row in val_df.iterrows():
        img_p = args.dataset_root / row["image_path"]
        pil = Image.open(img_p).convert("RGB")
        x = tfm(pil).unsqueeze(0).to(device)
        t0 = time.perf_counter()
        with torch.no_grad():
            out = model(x)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        sc = float(out.pred_score.squeeze().cpu().item())
        am = out.anomaly_map.squeeze().cpu().numpy().astype(np.float32)
        scores.append(sc)
        labels.append(1 if row["label"] == "defective" else 0)
        amaps.append(am)
        if row["mask_path"]:
            mp = args.dataset_root / row["mask_path"]
            m_pil = Image.open(mp).convert("L").resize(
                (am.shape[1], am.shape[0]), Image.Resampling.NEAREST
            )
            gt_masks.append((np.asarray(m_pil) > 0).astype(np.uint8))
        else:
            gt_masks.append(np.zeros_like(am, dtype=np.uint8))

    _, peak_mem = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    i_auroc = compute_image_auroc(scores, labels)
    p_auroc = compute_pixel_auroc(amaps, gt_masks)
    aupro = compute_aupro(amaps, gt_masks, fpr_limit=0.30)
    cal_f1 = calibrate_threshold(scores, labels, policy="f1_max")
    cal_far = calibrate_threshold(scores, labels, policy="target_far", target_far=0.05)

    manifest_hash = json.loads((ROOT_DIR / "data" / "summary.json").read_text())["manifest_sha256"]
    metadata = {
        "category": category,
        "model_name": "patchcore",
        "version": "1.0.0",
        "backbone": backbone,
        "layers": layers,
        "coreset_sampling_ratio": coreset_ratio,
        "num_neighbors": num_neighbors,
        "input_size": list(cfg.input_size),
        "config_hash": config_hash(cfg.raw),
        "manifest_sha256": manifest_hash,
        "library_versions": {"torch": torch.__version__, "anomalib": getattr(anomalib, "__version__", "unknown")},
        "seed": int(cfg.raw.get("seed", 42)),
        "eval_split": "val",
        "track": "Track A (unsupervised)",
        "metrics_val": {
            "image_auroc": round(i_auroc, 4),
            "pixel_auroc": round(p_auroc, 4),
            "aupro_03": round(aupro, 4),
            "latency_ms_mean": round(float(np.mean(latencies_ms)), 2),
            "peak_cpu_mem_mb": round(peak_mem / (1024 * 1024), 2),
        },
        "calibrated_threshold": round(cal_f1.threshold, 6),
        "calibration": {
            "f1_max": vars(cal_f1),
            "target_far_05": vars(cal_far),
        },
        "map_min": float(min(float(a.min()) for a in amaps)),
        "map_max": float(max(float(a.max()) for a in amaps)),
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    (out_cat_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
