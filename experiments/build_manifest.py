"""Phase 1: Build a leakage-safe, versioned manifest for the HSS-IAD dataset.

Scans all 7 HSS-IAD categories, ignores macOS metadata (__MACOSX, ._* and .DS_Store),
matches defect masks and foreground DISthresh masks, checks image/mask integrity,
groups near-duplicates via a 16x16 perceptual average hash, performs stratified
group-aware val/test splitting (35% val / 65% test) on the original test folders,
and writes:
  - data/manifest.csv
  - data/integrity_issues.csv
  - data/category_counts.csv
  - data/defect_area_stats.csv
  - data/summary.json
  - reports/gallery.png
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageOps
from scipy.spatial.distance import cdist

CATEGORIES: dict[str, str] = {
    "Casting_class1": "object",
    "Casting_class2": "object",
    "Casting_class3": "object",
    "KolektorSDD": "texture",
    "KolektorSDD2": "texture",
    "Magnetic-tile-defect": "texture",
    "STEEL": "texture",
}

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
MASK_SUFFIXES = ("_mask", "_GT", "_label")


@dataclass
class IntegrityIssue:
    category: str
    origin: str
    image_path: str
    mask_path: str
    issue_type: str
    detail: str


def is_valid_file(path: Path) -> bool:
    """Ignore macOS AppleDouble files, .DS_Store, and __MACOSX directories."""
    if not path.is_file():
        return False
    name = path.name
    if name.startswith("._") or name == ".DS_Store":
        return False
    if "__MACOSX" in path.parts:
        return False
    return path.suffix.lower() in IMAGE_EXTS


def resolve_dataset_root(raw_root: Path) -> Path:
    """Handle nested HSS-IAD/HSS-IAD extraction automatically."""
    if (raw_root / "Casting_class1").is_dir():
        return raw_root
    nested = raw_root / "HSS-IAD"
    if (nested / "Casting_class1").is_dir():
        return nested
    raise FileNotFoundError(
        f"Could not find HSS-IAD category folders under {raw_root} or {nested}"
    )


def strip_mask_suffix(stem: str) -> str:
    for suffix in MASK_SUFFIXES:
        if stem.endswith(suffix):
            return stem[: -len(suffix)]
    return stem


def compute_ahash16(img: Image.Image) -> np.ndarray:
    """Compute a 16x16 (256-bit) average hash boolean vector."""
    gray = ImageOps.exif_transpose(img).convert("L").resize((16, 16), Image.Resampling.BILINEAR)
    arr = np.asarray(gray, dtype=np.float32)
    mean = float(arr.mean())
    return (arr > mean).reshape(-1)


def group_near_duplicates(
    hashes: list[np.ndarray],
    max_hamming: int = 8,
) -> list[int]:
    """Union-find connected components for 16x16 aHash within Hamming <= max_hamming."""
    n = len(hashes)
    if n == 0:
        return []
    if n == 1:
        return [0]

    # Exact hash deduplication first to speed up O(N^2) pairwise checks
    unique_bytes: dict[bytes, list[int]] = defaultdict(list)
    for idx, h in enumerate(hashes):
        unique_bytes[np.packbits(h).tobytes()].append(idx)

    unique_keys = list(unique_bytes.keys())
    m = len(unique_keys)
    u_arr = np.vstack([np.unpackbits(np.frombuffer(k, dtype=np.uint8)) for k in unique_keys]).astype(
        np.uint8
    )

    parent = list(range(m))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    if max_hamming >= 0 and m > 1:
        # Fast pairwise Hamming distance via scipy cdist on uint8 bit vectors
        chunk = 1024
        for start in range(0, m, chunk):
            end = min(m, start + chunk)
            block = u_arr[start:end]
            for j_start in range(start, m, chunk):
                j_end = min(m, j_start + chunk)
                other = u_arr[j_start:j_end]
                dists = np.rint(cdist(block, other, metric="hamming") * 256.0).astype(np.int32)
                xs, ys = np.where(dists <= max_hamming)
                for x_off, y_off in zip(xs.tolist(), ys.tolist()):
                    gi = start + x_off
                    gj = j_start + y_off
                    if gi < gj:
                        union(gi, gj)

    # Map back to original indices with deterministic sequential group IDs
    root_to_gid: dict[int, int] = {}
    out = [0] * n
    for u_idx, orig_indices in enumerate(unique_bytes.values()):
        r = find(u_idx)
        if r not in root_to_gid:
            root_to_gid[r] = len(root_to_gid)
        gid = root_to_gid[r]
        for orig_idx in orig_indices:
            out[orig_idx] = gid
    return out


def stratified_group_split(
    records: list[dict],
    val_frac: float = 0.35,
    seed: int = 42,
) -> None:
    """Assign 'val' vs 'test' in-place for original test records, grouped by dup_group.

    Stratifies per (category, label) while ensuring no dup_group ever spans splits.
    """
    rng = np.random.default_rng(seed)

    # First check if any dup_group spans multiple categories or labels (rare, handle cleanly)
    by_cat_label: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for rec in records:
        if rec["split"] == "train":
            continue
        by_cat_label[(rec["category"], rec["label"])].append(rec)

    # Track global dup_group -> assigned split so even cross-label collisions never split a group
    group_assignment: dict[str, str] = {}

    for (cat, label), items in sorted(by_cat_label.items()):
        groups: dict[str, list[dict]] = defaultdict(list)
        for item in items:
            groups[item["dup_group"]].append(item)

        group_ids = sorted(groups.keys())
        # Deterministic shuffle per stratum
        perm = rng.permutation(len(group_ids))
        shuffled_gids = [group_ids[i] for i in perm]

        total_items = len(items)
        target_val = max(1, int(round(total_items * val_frac))) if total_items > 1 else 0

        val_count = 0
        # Account for any groups already locked by another label in same category
        remaining_gids: list[str] = []
        for gid in shuffled_gids:
            if gid in group_assignment:
                if group_assignment[gid] == "val":
                    val_count += len(groups[gid])
            else:
                remaining_gids.append(gid)

        # Greedy assignment preferring groups that keep val_count closest to target_val
        for idx, gid in enumerate(remaining_gids):
            g_size = len(groups[gid])
            # Ensure test split is never left empty when total_items >= 2
            remaining_after = sum(len(groups[g]) for g in remaining_gids[idx + 1 :])
            can_take_val = (val_count + g_size) < total_items or remaining_after > 0
            if val_count < target_val and can_take_val:
                # Choose val if it gets us closer or doesn't overshoot excessively
                if (val_count + g_size - target_val) <= (target_val - val_count) or val_count == 0:
                    group_assignment[gid] = "val"
                    val_count += g_size
                else:
                    group_assignment[gid] = "test"
            else:
                group_assignment[gid] = "test"

        for item in items:
            item["split"] = group_assignment[item["dup_group"]]


def scan_category(
    dataset_root: Path,
    category: str,
    kind: str,
    hash_threshold: int,
) -> tuple[list[dict], list[IntegrityIssue]]:
    """Scan a single HSS-IAD category and return image records + integrity issues."""
    cat_dir = dataset_root / category
    if not cat_dir.is_dir():
        raise FileNotFoundError(f"Missing category directory: {cat_dir}")

    issues: list[IntegrityIssue] = []
    raw_items: list[dict] = []

    # Index DISthresh foreground masks (castings)
    fg_index: dict[str, Path] = {}
    fg_dir = cat_dir / "DISthresh" / "good"
    if fg_dir.is_dir():
        for p in sorted(fg_dir.iterdir()):
            if is_valid_file(p):
                fg_index[p.stem] = p

    # Index ground_truth masks per subfolder
    gt_index: dict[str, dict[str, Path]] = {}
    gt_root = cat_dir / "ground_truth"
    if gt_root.is_dir():
        for sub in sorted(gt_root.iterdir()):
            if not sub.is_dir() or sub.name.startswith("._") or sub.name == "__MACOSX":
                continue
            sub_map: dict[str, Path] = {}
            for p in sorted(sub.iterdir()):
                if is_valid_file(p):
                    sub_map[strip_mask_suffix(p.stem)] = p
            gt_index[sub.name] = sub_map

    matched_gt: set[Path] = set()

    # 1. train/good
    train_good = cat_dir / "train" / "good"
    for img_path in sorted(train_good.iterdir()):
        if not is_valid_file(img_path):
            continue
        fg_path = fg_index.get(img_path.stem)
        raw_items.append(
            {
                "category": category,
                "kind": kind,
                "origin": "train/good",
                "label": "good",
                "split": "train",
                "abs_image_path": img_path,
                "abs_mask_path": None,
                "abs_fg_mask_path": fg_path,
            }
        )

    # 2. test/*
    test_root = cat_dir / "test"
    for sub in sorted(test_root.iterdir()):
        if not sub.is_dir() or sub.name.startswith("._") or sub.name == "__MACOSX":
            continue
        is_good = sub.name == "good"
        label = "good" if is_good else "defective"
        sub_gt_map = gt_index.get(sub.name, {})
        for img_path in sorted(sub.iterdir()):
            if not is_valid_file(img_path):
                continue
            mask_path = None if is_good else sub_gt_map.get(img_path.stem)
            if not is_good:
                if mask_path is None:
                    issues.append(
                        IntegrityIssue(
                            category=category,
                            origin=f"test/{sub.name}",
                            image_path=img_path.relative_to(dataset_root).as_posix(),
                            mask_path="",
                            issue_type="missing_mask",
                            detail=f"No matching mask found in ground_truth/{sub.name}",
                        )
                    )
                else:
                    matched_gt.add(mask_path)

            fg_path = fg_index.get(img_path.stem) if is_good else None
            raw_items.append(
                {
                    "category": category,
                    "kind": kind,
                    "origin": f"test/{sub.name}",
                    "label": label,
                    "split": "pending_eval",
                    "abs_image_path": img_path,
                    "abs_mask_path": mask_path,
                    "abs_fg_mask_path": fg_path,
                }
            )

    # Check orphan ground_truth masks
    for sub_name, sub_map in gt_index.items():
        for _, mpath in sorted(sub_map.items()):
            if mpath not in matched_gt:
                issues.append(
                    IntegrityIssue(
                        category=category,
                        origin=f"ground_truth/{sub_name}",
                        image_path="",
                        mask_path=mpath.relative_to(dataset_root).as_posix(),
                        issue_type="orphan_mask",
                        detail="Ground truth mask has no matching test image",
                    )
                )

    # Read dimensions, defect area fraction, and compute 16x16 aHash per image in parallel
    def _inspect_one(item: dict) -> tuple[dict | None, np.ndarray | None, list[IntegrityIssue]]:
        local_issues: list[IntegrityIssue] = []
        img_path: Path = item["abs_image_path"]
        mask_path: Path | None = item["abs_mask_path"]
        fg_path: Path | None = item["abs_fg_mask_path"]
        rel_img = img_path.relative_to(dataset_root).as_posix()
        rel_mask = mask_path.relative_to(dataset_root).as_posix() if mask_path else ""
        rel_fg = fg_path.relative_to(dataset_root).as_posix() if fg_path else ""

        try:
            with Image.open(img_path) as im:
                im = ImageOps.exif_transpose(im)
                w, h = im.size
                ahash = compute_ahash16(im)
        except Exception as exc:
            local_issues.append(
                IntegrityIssue(
                    category=category,
                    origin=item["origin"],
                    image_path=rel_img,
                    mask_path=rel_mask,
                    issue_type="unreadable_image",
                    detail=str(exc),
                )
            )
            return None, None, local_issues

        defect_area_frac = 0.0
        if mask_path is not None:
            try:
                with Image.open(mask_path) as mim:
                    mw, mh = mim.size
                    if (mw, mh) != (w, h):
                        local_issues.append(
                            IntegrityIssue(
                                category=category,
                                origin=item["origin"],
                                image_path=rel_img,
                                mask_path=rel_mask,
                                issue_type="size_mismatch",
                                detail=f"image=({w},{h}) vs mask=({mw},{mh})",
                            )
                        )
                    m_arr = np.asarray(mim.convert("L"), dtype=np.uint8)
                    fg_pixels = int(np.count_nonzero(m_arr > 0))
                    if fg_pixels == 0:
                        local_issues.append(
                            IntegrityIssue(
                                category=category,
                                origin=item["origin"],
                                image_path=rel_img,
                                mask_path=rel_mask,
                                issue_type="empty_mask",
                                detail="Defective mask has 0 positive pixels",
                            )
                        )
                    defect_area_frac = fg_pixels / float(mw * mh)
            except Exception as exc:
                local_issues.append(
                    IntegrityIssue(
                        category=category,
                        origin=item["origin"],
                        image_path=rel_img,
                        mask_path=rel_mask,
                        issue_type="unreadable_mask",
                        detail=str(exc),
                    )
                )

        if fg_path is not None:
            try:
                with Image.open(fg_path) as fim:
                    fw, fh = fim.size
                    if (fw, fh) != (w, h):
                        local_issues.append(
                            IntegrityIssue(
                                category=category,
                                origin=item["origin"],
                                image_path=rel_img,
                                mask_path=rel_fg,
                                issue_type="fg_size_mismatch",
                                detail=f"image=({w},{h}) vs fg_mask=({fw},{fh})",
                            )
                        )
            except Exception as exc:
                local_issues.append(
                    IntegrityIssue(
                        category=category,
                        origin=item["origin"],
                        image_path=rel_img,
                        mask_path=rel_fg,
                        issue_type="unreadable_fg_mask",
                        detail=str(exc),
                    )
                )

        rec = {
            "category": category,
            "kind": kind,
            "origin": item["origin"],
            "label": item["label"],
            "split": item["split"],
            "image_path": rel_img,
            "mask_path": rel_mask,
            "fg_mask_path": rel_fg,
            "width": w,
            "height": h,
            "defect_area_frac": round(defect_area_frac, 6),
            "dup_group": "",
        }
        return rec, ahash, local_issues

    valid_records: list[dict] = []
    train_hashes: list[np.ndarray] = []
    train_indices: list[int] = []
    eval_hashes: list[np.ndarray] = []
    eval_indices: list[int] = []

    with ThreadPoolExecutor(max_workers=8) as pool:
        for rec, ahash, local_issues in pool.map(_inspect_one, raw_items):
            issues.extend(local_issues)
            if rec is None or ahash is None:
                continue
            idx = len(valid_records)
            valid_records.append(rec)
            if rec["split"] == "train":
                train_hashes.append(ahash)
                train_indices.append(idx)
            else:
                eval_hashes.append(ahash)
                eval_indices.append(idx)

    # Group near-duplicates separately within train and eval (test/*) so no dup_group
    # ever spans train vs val/test while preventing near-duplicate leakage between val & test.
    tr_gids = group_near_duplicates(train_hashes, max_hamming=hash_threshold)
    for rec_idx, gid in zip(train_indices, tr_gids):
        valid_records[rec_idx]["dup_group"] = f"{category}_tr_g{gid:04d}"

    ev_gids = group_near_duplicates(eval_hashes, max_hamming=hash_threshold)
    for rec_idx, gid in zip(eval_indices, ev_gids):
        valid_records[rec_idx]["dup_group"] = f"{category}_ev_g{gid:04d}"

    return valid_records, issues


def build_gallery(
    df: pd.DataFrame,
    dataset_root: Path,
    out_path: Path,
    tile_w: int = 256,
    tile_h: int = 256,
) -> None:
    """Create a 7x3 inspection gallery (train/good, test/defective + red mask, DISthresh or test/good)."""
    categories = list(CATEGORIES.keys())
    cols = 3
    pad = 12
    header_h = 34
    label_h = 22
    canvas_w = cols * tile_w + (cols + 1) * pad + 180
    canvas_h = len(categories) * (tile_h + label_h + pad) + header_h + pad

    canvas = Image.new("RGB", (canvas_w, canvas_h), (20, 24, 30))
    draw = ImageDraw.Draw(canvas)
    headers = ["Category", "train / good", "test / defective + GT", "DISthresh / test good"]
    x_positions = [pad, 180 + pad, 180 + pad * 2 + tile_w, 180 + pad * 3 + tile_w * 2]
    for title, xp in zip(headers, x_positions):
        draw.text((xp, 10), title, fill=(220, 228, 240))

    for row_idx, cat in enumerate(categories):
        y0 = header_h + row_idx * (tile_h + label_h + pad)
        sub_df = df[df["category"] == cat]
        draw.text((pad, y0 + tile_h // 2), f"{cat}\n({CATEGORIES[cat]})", fill=(180, 200, 225))

        # Col 1: train/good
        train_row = sub_df[sub_df["split"] == "train"].iloc[0]
        # Col 2: test defective with largest non-tiny mask for visibility
        def_rows = sub_df[(sub_df["label"] == "defective") & (sub_df["mask_path"] != "")]
        def_row = def_rows.sort_values("defect_area_frac", ascending=False).iloc[
            min(len(def_rows) // 3, len(def_rows) - 1)
        ]
        # Col 3: DISthresh fg mask if available, else test/good
        fg_rows = sub_df[sub_df["fg_mask_path"] != ""]
        col3_row = fg_rows.iloc[0] if len(fg_rows) > 0 else sub_df[(sub_df["split"] != "train") & (sub_df["label"] == "good")].iloc[0]

        def render_tile(img_rel: str, mask_rel: str = "", overlay_color=(255, 64, 64)) -> Image.Image:
            im = Image.open(dataset_root / img_rel).convert("RGB")
            im = ImageOps.contain(im, (tile_w, tile_h))
            bg = Image.new("RGB", (tile_w, tile_h), (12, 14, 18))
            ox = (tile_w - im.width) // 2
            oy = (tile_h - im.height) // 2
            bg.paste(im, (ox, oy))
            if mask_rel:
                mim = Image.open(dataset_root / mask_rel).convert("L")
                mim = mim.resize(im.size, Image.Resampling.NEAREST)
                m_arr = np.asarray(mim) > 0
                bg_arr = np.asarray(bg).copy()
                patch = bg_arr[oy : oy + im.height, ox : ox + im.width]
                patch[m_arr] = (
                    0.45 * patch[m_arr] + 0.55 * np.array(overlay_color, dtype=np.float32)
                ).astype(np.uint8)
                bg_arr[oy : oy + im.height, ox : ox + im.width] = patch
                bg = Image.fromarray(bg_arr)
            return bg

        tiles = [
            (render_tile(train_row["image_path"]), Path(train_row["image_path"]).name),
            (
                render_tile(def_row["image_path"], def_row["mask_path"], (255, 50, 50)),
                f"{Path(def_row['image_path']).name} ({def_row['defect_area_frac']*100:.2f}%)",
            ),
            (
                render_tile(
                    col3_row["fg_mask_path"] if col3_row["fg_mask_path"] else col3_row["image_path"]
                ),
                "DISthresh FG mask" if col3_row["fg_mask_path"] else f"test/good: {Path(col3_row['image_path']).name}",
            ),
        ]

        for col_idx, (tile, caption) in enumerate(tiles):
            xp = x_positions[col_idx + 1]
            canvas.paste(tile, (xp, y0))
            draw.text((xp, y0 + tile_h + 4), caption[:38], fill=(160, 172, 188))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Phase 1 HSS-IAD manifest.")
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=Path("HSS-IAD"),
        help="Path to raw HSS-IAD folder (handles nested HSS-IAD/HSS-IAD).",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("data"))
    parser.add_argument("--reports-dir", type=Path, default=Path("reports"))
    parser.add_argument("--val-frac", type=float, default=0.35)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--hash-threshold",
        type=int,
        default=8,
        help="Max 256-bit aHash Hamming distance to treat two images as near-duplicates.",
    )
    args = parser.parse_args()

    dataset_root = resolve_dataset_root(args.dataset_root.resolve())
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.reports_dir.mkdir(parents=True, exist_ok=True)

    all_records: list[dict] = []
    all_issues: list[IntegrityIssue] = []

    for cat, kind in CATEGORIES.items():
        recs, issues = scan_category(dataset_root, cat, kind, args.hash_threshold)
        all_records.extend(recs)
        all_issues.extend(issues)

    stratified_group_split(all_records, val_frac=args.val_frac, seed=args.seed)

    df = pd.DataFrame(
        all_records,
        columns=[
            "category",
            "kind",
            "origin",
            "label",
            "split",
            "image_path",
            "mask_path",
            "fg_mask_path",
            "width",
            "height",
            "defect_area_frac",
            "dup_group",
        ],
    )
    df = df.sort_values(["category", "split", "label", "image_path"]).reset_index(drop=True)

    manifest_path = args.output_dir / "manifest.csv"
    df.to_csv(manifest_path, index=False, lineterminator="\n")

    issues_df = pd.DataFrame([vars(i) for i in all_issues])
    if issues_df.empty:
        issues_df = pd.DataFrame(
            columns=["category", "origin", "image_path", "mask_path", "issue_type", "detail"]
        )
    issues_df.to_csv(args.output_dir / "integrity_issues.csv", index=False, lineterminator="\n")

    # Category counts
    counts = (
        df.groupby(["category", "kind", "split", "label"], as_index=False)
        .size()
        .pivot(index=["category", "kind"], columns=["split", "label"], values="size")
        .fillna(0)
        .astype(int)
    )
    counts.columns = [f"{s}_{l}" for s, l in counts.columns]
    counts = counts.reset_index()
    fg_counts = df[df["fg_mask_path"] != ""].groupby("category").size().rename("fg_masks")
    dup_counts = df.groupby("category")["dup_group"].nunique().rename("unique_dup_groups")
    largest_group = (
        df.groupby(["category", "dup_group"]).size().groupby("category").max().rename("max_dup_group_size")
    )
    counts = counts.merge(fg_counts, on="category", how="left")
    counts = counts.merge(dup_counts, on="category", how="left")
    counts = counts.merge(largest_group, on="category", how="left")
    counts["fg_masks"] = counts["fg_masks"].fillna(0).astype(int)
    counts["total_images"] = df.groupby("category").size().reindex(counts["category"]).values
    counts.to_csv(args.output_dir / "category_counts.csv", index=False, lineterminator="\n")

    # Defect area stats
    def_df = df[df["label"] == "defective"]
    area_rows = []
    for cat in CATEGORIES:
        sub = def_df[def_df["category"] == cat]["defect_area_frac"]
        area_rows.append(
            {
                "category": cat,
                "defective_count": int(len(sub)),
                "min_area_frac": float(sub.min()) if len(sub) else 0.0,
                "p10_area_frac": float(sub.quantile(0.10)) if len(sub) else 0.0,
                "median_area_frac": float(sub.median()) if len(sub) else 0.0,
                "mean_area_frac": float(sub.mean()) if len(sub) else 0.0,
                "p90_area_frac": float(sub.quantile(0.90)) if len(sub) else 0.0,
                "max_area_frac": float(sub.max()) if len(sub) else 0.0,
                "tiny_lt_0_1pct": int((sub < 0.001).sum()),
                "small_lt_0_5pct": int((sub < 0.005).sum()),
            }
        )
    area_df = pd.DataFrame(area_rows)
    area_df.to_csv(args.output_dir / "defect_area_stats.csv", index=False, lineterminator="\n")

    manifest_sha256 = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    summary = {
        "dataset_root": dataset_root.as_posix(),
        "seed": args.seed,
        "val_frac": args.val_frac,
        "hash_threshold": args.hash_threshold,
        "total_images": int(len(df)),
        "splits": df["split"].value_counts().to_dict(),
        "labels": df["label"].value_counts().to_dict(),
        "integrity_issue_counts": issues_df["issue_type"].value_counts().to_dict(),
        "manifest_sha256": manifest_sha256,
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    build_gallery(df, dataset_root, args.reports_dir / "gallery.png")

    print("Manifest built successfully:")
    print(json.dumps(summary, indent=2))
    print("\nCategory counts:")
    print(counts.to_string(index=False))
    print("\nDefect area stats:")
    print(area_df.to_string(index=False))
    if not issues_df.empty:
        print("\nIntegrity issues summary:")
        print(issues_df.groupby(["category", "issue_type"]).size().to_string())


if __name__ == "__main__":
    main()
