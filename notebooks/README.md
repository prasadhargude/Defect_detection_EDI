# Kaggle 2× T4 GPU Training Notebooks

Train all GPU ML models on Kaggle (Accelerator: **GPU T4 x2**) or Google Colab (T4), then download the exported `.zip` and extract into `models/` (`c:\edi3\models\`).

## Recommended Kaggle Input Setup
1. Upload `HSS-IAD` dataset as a Kaggle dataset (or use an existing HSS-IAD dataset).
2. Upload your local `data/manifest.csv` (which already contains the leakage-safe `train`/`val`/`test` split and `fold` column!) as a small companion Kaggle dataset so Kaggle uses the **exact same splits** as your local repo.

## Notebooks in Phase Order
1. **`kaggle_phase2_patchcore.ipynb`** — Trains 7 class-separated `PatchCore` baselines across 2× T4 GPUs, calibrates `f1_max` and `target_far` thresholds on `val`, and exports `/kaggle/working/models_patchcore.zip`.
2. **`kaggle_phase3_comparison_unified.ipynb`** — Trains `EfficientAD` (and optionally `Dinomaly`/`UniAD`) on `val` for Research Questions 1 & 2, exporting `/kaggle/working/models_phase3.zip`.
3. **`kaggle_phase3_5_dinomaly.ipynb`** — Storage-safe Phase 3.5 notebook dedicated to `Dinomaly` (class-separated + `unified`) and `UniAD` (`unified`), deleting Lightning `.ckpt` checkpoints per job and exporting lightweight `model.onnx` + `metadata.json` into `/kaggle/working/models_phase3_5_dinomaly.zip`.
4. **`kaggle_phase4_yolo_seg.ipynb`** — Trains 5-fold CV `YOLO11-seg` (`anomaly` class) on `val` folds (DDP across 2× T4 GPUs) + synthetic ablation, exporting `/kaggle/working/models_yolo_seg.zip`.
5. **`kaggle_phase8_final_test.ipynb`** — Frozen single-run evaluation on the locked `test` split (run **only once** after all configs and thresholds are frozen).
