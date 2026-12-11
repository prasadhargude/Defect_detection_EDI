# Phase 2 Report: PatchCore Baseline (`split == val`)

## 1. Training & Export Configuration
- **Backbone:** `wide_resnet50_2` (`IMAGENET1K_V1`), concatenated smoothed `layer2` + `layer3` embeddings (`1,536` dims).
- **Training split:** Strictly `split == train` (`train/good` only).
- **Coreset selection:** Bounded per-image patch sampling (`<= 100,000` raw patches) + Johnson–Lindenstrauss (`1536 -> 128`) GPU `KCenterGreedy` (`6,000–8,000` coreset vectors per category).
- **Export format:** TorchScript (`model.pt`) + ONNX (`model.onnx`, `opset=17`, `onnx_expects_01=true`, verified with `onnxruntime`).

## 2. Measured Validation Results (`split == val`, Track A — Unsupervised)

| Category | Kind | Input Size | I-AUROC | P-AUROC | AUPRO@0.3 | GPU Latency (ms) | Calibrated `thr_f1` |
| --- | --- | :---: | ---: | ---: | ---: | ---: | ---: |
| `Casting_class1` | object | 384×384 | 0.2143 | 0.7518 | 0.2955 | 57.74 | 2.6861 |
| `Casting_class2` | object | 384×384 | 0.5504 | 0.7755 | 0.3576 | 54.71 | 2.7350 |
| `Casting_class3` | object | 384×384 | 0.6667 | 0.7656 | 0.2771 | 52.92 | 2.8840 |
| `KolektorSDD` | texture | 512×256 | 0.9444 | 0.9247 | 0.7173 | 51.71 | 2.1019 |
| `KolektorSDD2` | texture | 512×256 | 0.9746 | 0.9565 | 0.9079 | 42.86 | 1.9606 |
| `Magnetic-tile-defect` | texture | 384×384 | 0.9576 | 0.7364 | 0.6880 | 40.38 | 2.2421 |
| `STEEL` | texture | 256×768 | 0.6646 | 0.8639 | 0.5495 | 46.65 | 2.2075 |

## 3. Observations & Failure Modes
1. **Strong texture performance:** `KolektorSDD` (`0.9444` I-AUROC), `KolektorSDD2` (`0.9746` I-AUROC / `0.9079` AUPRO), and `Magnetic-tile-defect` (`0.9576` I-AUROC) achieve strong detection and localization.
2. **Casting object weakness (`Casting_class1..3`):** Pixel-level `P-AUROC` is moderate (`0.75–0.78`), while image-level `I-AUROC` is low (`0.214` on `Casting_class1`, which only has 4 normal `val` images). Because `pred_score` uses unmasked spatial `max`, background/fixture edge variation on casting images inflates normal image scores; this motivates Phase 3 (Dinomaly / EfficientAD), Phase 4 (YOLO11-seg), and Phase 5 (casting foreground geometry).
