# Drop-In Trained Models Folder (`models/`)

Place your trained model files from Kaggle / Colab here. The FastAPI backend (`service/main.py`) and `ModelRegistry` automatically scan this folder on startup and whenever you click **Rescan `models/`** in the UI (`POST /api/models/reload`).

## Supported Layouts

### Option 1: Structured Export (Direct unzip from Kaggle notebooks)
```
models/
  patchcore/
    Casting_class1/
      model.onnx        # or model.pt / weights.ckpt
      metadata.json     # calibrated threshold, metrics, input_size
    Casting_class2/...
  efficientad/
    Casting_class1/...
  dinomaly/
    unified/...         # or per-category folders
  uniad/
    unified/...
  yolo_seg/
    unified/            # or per-category folders
      best.onnx         # or best.pt
      metadata.json
```

### Option 2: Flat File Drop-In
Drop files directly into `models/` using `<model>_<category>.<ext>`:
- `models/patchcore_Casting_class1.onnx` (or `.pt`)
- `models/efficientad_STEEL.onnx`
- `models/dinomaly_unified.onnx`
- `models/yolo_seg_unified.onnx` (or `yolo_Casting_class1.pt`)

> **Tip:** Export `.onnx` alongside `.pt` from the Kaggle notebooks (already enabled in our notebooks!) so inference works locally with lightweight `onnxruntime` without needing CUDA or `anomalib` installed locally.
