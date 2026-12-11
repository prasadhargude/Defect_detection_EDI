# HSS-IAD Industrial Inspection System

Hybrid multi-model inspection platform and research benchmark for **HSS-IAD** (7 metallic component and surface categories: `Casting_class1`, `Casting_class2`, `Casting_class3`, `KolektorSDD`, `KolektorSDD2`, `Magnetic-tile-defect`, `STEEL`).

## Architecture & Repository Layout

```
c:\edi3\
  configs/        YAML configs (defaults.yaml, models.yaml, categories/, fusion/)
  data/           Phase 1 manifest.csv, category_counts.csv, defect_area_stats.csv, summary.json
  experiments/    build_manifest.py, train_patchcore.py, train_unified.py, train_yolo.py, calibrate_geometry.py, evaluate.py
  inspector/      Shared library (single PredictionResult interface)
    models/       PatchCore, EfficientAD, Dinomaly, UniAD, YOLO11-Seg + ModelRegistry
    geometry/     OpenCV/SciPy casting-only geometry branch
    fusion/       Rule-based + learned (GroupKFold) fusion + reason codes
    metrics/      I-AUROC, P-AUROC, AUPRO@0.3, Dice/IoU, threshold calibration, FAR/FRR/Review
  models/         Drop-in folder for Kaggle/Colab trained weights (.onnx / .pt / metadata.json)
  notebooks/      Kaggle 2x T4 GPU training notebooks (Phases 2, 3, 4, 8)
  reports/        Phase 1 & Phase 5 reports + visual gallery
  service/        FastAPI backend + SQLAlchemy persistence + local image/overlay store
  shield-sight-quality-platform/  Cleaned React + Vite + TanStack Router console (no Lovable)
  tests/          Unit & end-to-end API tests
```

## Quick Start (Local)

### 1. Start the FastAPI Backend
```powershell
cd c:\edi3
python -m uvicorn service.main:app --host 127.0.0.1 --port 8000 --reload
```

### 2. Start the Frontend Console
```powershell
cd c:\edi3\shield-sight-quality-platform
npm run dev
```
Open `http://localhost:5173` — `/api/*` requests proxy automatically to `http://127.0.0.1:8000`.

### 3. Train ML Models on Kaggle 2× T4 GPUs & Drop into `models/`
1. Run `notebooks/kaggle_phase2_patchcore.ipynb`, `kaggle_phase3_comparison_unified.ipynb`, and `kaggle_phase4_yolo_seg.ipynb` on Kaggle (Accelerator: **GPU T4 x2**) using your `HSS-IAD` dataset and `data/manifest.csv`.
2. Download the exported `.zip` bundles (`models_patchcore.zip`, `models_phase3.zip`, `models_yolo_seg.zip`) and extract them into `c:\edi3\models\`.
3. Click **Rescan models/** in the AI Models page (or call `POST /api/models/reload`) — or upload `.onnx` / `.pt` / `metadata.json` directly through the UI.

## Tests
```powershell
cd c:\edi3
python -m pytest -k "not reproducibility" -v
```
