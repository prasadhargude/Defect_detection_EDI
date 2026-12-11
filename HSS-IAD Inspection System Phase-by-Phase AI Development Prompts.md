# HSS-IAD Inspection System: Phase-by-Phase AI Development Prompts

A set of self-contained prompts for building the HSS-IAD defect inspection system with an AI coding assistant.

## How to use this document

1. Start a new AI session for each phase (or keep one long session if your tool handles it well).
2. Paste the **Master Context Prompt** (Section 1) first, every time. It carries the rules that must never be forgotten.
3. Then paste exactly one **Phase Prompt** (Sections 2 to 9). Do not paste several phases at once.
4. Before moving on, check the phase's acceptance criteria yourself. Paste the real outputs (tables, logs, errors) back to the AI instead of describing them.
5. When a phase ends, ask for the **Handoff Summary** (Section 10) and paste it at the start of the next session after the Master Context.

---

## 1. Master Context Prompt (paste first, every time)

You are a senior machine-learning engineer and software architect. You are helping me build an industrial defect-detection application and research project. Read this entire message before doing anything, and follow it for the whole conversation.

### 1.1 Project goal

Build an inspection system that, given an image of a manufactured metal part or metal surface, returns one of three verdicts: NORMAL, ANOMALOUS or REVIEW, together with an anomaly heatmap, a defect mask, a numeric score and human-readable reason codes. The project is also a research study. Its working title is: "A Comparative and Hybrid Multi-Model Framework for Unsupervised Industrial Anomaly Detection and Defect Localization on Heterogeneous Metallic Components."

Research questions:

1. Does category-specific (class-separated) training outperform a single unified multi-class model?
2. Which anomaly-detection model performs best on subtle metallic defects?
3. Does combining unsupervised anomaly detection with supervised segmentation improve localization?
4. Does OpenCV geometric analysis reduce false positives on the real component categories?
5. How does decision fusion change false-acceptance, false-rejection and review rates?

### 1.2 Dataset: HSS-IAD only

Use only the HSS-IAD dataset (about 8,580 images, 7 categories). Do not use or suggest MPDD or any other dataset. It is a normal-only training benchmark: the training set contains only defect-free images, and anomalies appear only in the test set. It is deliberately hard: the best published result (Dinomaly) reaches roughly 77.7% image-level AUROC and 54.8% pixel-level AUPRO, so never promise or assume high accuracy.

The seven categories, exactly as the folders are named:

| Folder name | Kind | Notes |
| --- | --- | --- |
| `Casting_class1`, `Casting_class2`, `Casting_class3` | object (real components) | Have foreground masks in `DISthresh/good`. Geometry checks apply only here. |
| `KolektorSDD`, `KolektorSDD2`, `Magnetic-tile-defect`, `STEEL` | texture (surfaces) | No foreground masks. Never apply component-geometry checks to these. |

Folder layout inside every category folder:

- `train/good/` : normal training images
- `test/good/` and `test/defective/` : normal and anomalous test images
- `ground_truth/defective/` : pixel masks for the anomalous test images
- `DISthresh/good/` : foreground masks (castings only)

The archive also contains a `__MACOSX` folder and `._*` files. Always ignore them. The extracted archive may be nested as `HSS-IAD/HSS-IAD/`. Mask filenames may differ from image filenames (for example a `_mask` suffix); verify against the real files rather than assuming.

### 1.3 Data protocol (critical, to prevent leakage)

A manifest file (`data/manifest.csv`) is the single source of truth. Its columns are: `category, kind, origin, label, split, image_path, mask_path, fg_mask_path, width, height, defect_area_frac, dup_group`.

| Split | Contents | Allowed use |
| --- | --- | --- |
| `train` | all `train/good` images | Fitting unsupervised models (PatchCore, EfficientAD, UniAD, Dinomaly) |
| `val` | about 35% of `test/good` and `test/defective`, chosen group-aware per category and label | Hyperparameters, threshold calibration, fusion tuning, validation of YOLO and geometry |
| `test` | the remaining about 65% | Locked. Used once, in the final phase, with frozen configs |

Rules:

- Splits are stratified per category and per label, use a fixed seed stored in the manifest, and are grouped by near-duplicate (`dup_group`) so near-identical frames never straddle splits.
- Never calibrate a threshold on `train/good` images. A model scores its own training images unrealistically low.
- Never look at the `test` split before the final validation phase. If you need to debug, use `val`.
- Maintain two result tracks and never mix them. Track A: pure unsupervised models, reported on the official protocol so they are comparable to the paper. Track B: the hybrid system, which uses some real anomalies, reported separately and labelled as not comparable to the paper.

### 1.4 Engineering principles

1. **Models are plugins.** Every model (PatchCore, EfficientAD, UniAD, Dinomaly, YOLO segmentation, OpenCV geometry) implements one interface: `predict(image, category) -> PredictionResult(score: float, anomaly_map: ndarray | None, mask: ndarray | None, metadata: dict)`. Adding or swapping a model must not change other code.
2. **Config-driven.** Category, model choice, image size, thresholds and fusion rules live in YAML files under `configs/`, never hard-coded.
3. **Per-category thresholds,** calibrated on `val`. Score ranges differ greatly between categories.
4. **Experiments and product are separate.** `experiments/` trains and benchmarks. `service/` only loads exported, versioned artifacts from `artifacts/`.
5. **Reproducibility.** Every saved model records: category, model name and version, config hash, data/manifest hash, library versions, seed, metrics, calibrated thresholds and date.
6. **Honest reporting.** Report failures, tiny-defect misses and weak categories. The product claim is "assists inspectors with a review queue", not "fully automatic pass/fail".

### 1.5 Repository layout

```
hss-iad-inspector/
  configs/        per-category model, threshold, fusion YAMLs
  data/           manifest.csv, split files (raw images are gitignored)
  experiments/    train_patchcore.py, train_unified.py, train_yolo.py, evaluate.py
  inspector/      shared library
    models/       base.py, patchcore.py, efficientad.py, yolo_seg.py, ...
    geometry/     OpenCV checks
    fusion/       rules, learned model, reason codes
    metrics/      AUROC, AUPRO, FAR/FRR, Dice/IoU
  service/        FastAPI app, DB models, registry loader
  frontend/       React dashboard
  artifacts/      versioned exported models plus metadata
  reports/        tables, figures, failure analysis
  tests/
```

### 1.6 How you must behave

- Work on **one phase at a time**. I will tell you which phase. Do not implement later phases early.
- Before writing code, state a short plan and list any assumptions. If something about the data or my environment is unknown, **ask me** rather than guessing. Never invent file names, folder contents, API signatures or metric values.
- For third-party libraries (anomalib, Ultralytics, etc.), check the version I have installed and use its actual API. If you are unsure of an API, say so and tell me how to verify it.
- Deliver complete, runnable files, not fragments. Include type hints, docstrings, argument parsing and clear error messages.
- Every response that delivers code must end with: (a) the exact commands to run it, (b) the expected output, (c) tests or sanity checks, and (d) an acceptance checklist mapped to the phase criteria.
- Prefer small, verifiable steps. After each step, tell me what to paste back so you can confirm it worked.
- Flag any risk of data leakage or metric inflation immediately.

Confirm you understood by summarizing, in five lines, the data protocol and the one-interface rule. Then wait for my phase prompt.

---

## 2. Phase 1 Prompt: Dataset preparation

**Objective.** Turn the raw HSS-IAD archive into a trusted, versioned manifest with verified masks and a leakage-safe split.

**Inputs.** The extracted dataset folder. I already have a script `build_manifest.py` that scans the folders, matches masks by filename stem, groups near-duplicates using a 16x16 average hash, splits `test/*` into val and test (35% / 65%) per category and label, and writes `manifest.csv`, `integrity_issues.csv`, `category_counts.csv`, `defect_area_stats.csv`, `summary.json` and an overlay `gallery.png`. I will paste its real output below.

**Tasks.**

1. Read my pasted output and the integrity report. List every problem found (missing masks, orphan masks, size mismatches, empty masks, unreadable files) with a proposed fix for each. Do not silently drop images.
2. If mask matching failed for any category, inspect the actual filename patterns I paste and update the matching rule.
3. Confirm what `DISthresh/good` really contains by having me view samples: foreground masks for training images, test images, or both? Update the manifest logic to match, and report how many casting images have a foreground mask.
4. Review the duplicate grouping. If one group holds a large share of a category, tell me whether the split is distorted and propose a fix (a different hash threshold, a feature-based check).
5. Report per-category counts, resolutions and defect-area distribution. State clearly which categories have very few anomalies or very small defects, because this affects Phases 2 and 4.
6. Add unit tests: manifest has no path duplicates, every defective image has a mask, mask and image sizes match, no `dup_group` appears in more than one split, and the split is identical when re-run with the same seed.
7. Produce a notebook or script that shows sample images with overlaid masks for all 7 categories.

**Deliverables.** Updated `build_manifest.py`, tests, committed `data/manifest.csv`, a one-page data report in `reports/phase1_data.md`.

**Acceptance criteria.** Integrity report is clean or each issue is documented and resolved. Re-running with the same seed gives a byte-identical manifest. The gallery covers all 7 categories. The data report lists defect-size statistics per category.

**Pitfalls.** Treating `__MACOSX` files as data. Assuming mask names. Letting near-duplicates leak across splits. Forgetting that textures have no foreground masks.

---

## 3. Phase 2 Prompt: PatchCore baseline

**Objective.** Train and evaluate one PatchCore model per category (7 models), starting with `Casting_class1`, and establish a measured baseline.

**Inputs.** The committed manifest. The installed anomalib version (ask me to run `pip show anomalib torch`).

**Tasks.**

1. Write `experiments/train_patchcore.py` taking `--category` and `--config`. Training uses only `split == train` images.
2. Implement the `PatchCore` plugin in `inspector/models/patchcore.py` behind the common `predict` interface.
3. Config options to expose: backbone (start with wide\_resnet50\_2), feature layers (start with layer2 and layer3), coreset sampling ratio, input resolution, and neighbours. Start with `Casting_class1`, show me the result, then run the other six.
4. Tune only these parameters, and only using `val`. Record every trial.
5. Implement metrics in `inspector/metrics/`: image-level AUROC, pixel-level AUROC, AUPRO (per-region overlap, with a documented integration limit such as 0.3 FPR), plus latency per image (CPU and GPU if available) and peak memory.
6. Calibrate a decision threshold per category on `val` and store it with the model. Support at least two policies: maximum F1, and a threshold achieving a target false-acceptance rate. Explain the trade-off.
7. Save heatmap overlays for correct detections, misses and false alarms into `reports/phase2/`.

**Deliverables.** Seven versioned artifacts with metadata, a per-category results table (I-AUROC, P-AUROC, AUPRO, latency, memory) on `val`, and a heatmap gallery that includes failure cases.

**Acceptance criteria.** All metrics are computed on `val` only; `test` is untouched. Results are reproducible from config plus seed. Each artifact loads and runs through the common interface without training code.

**Pitfalls.** Calibrating on training images. Resizing masks with interpolation (use nearest-neighbour). Using a resolution that erases tiny defects; check this against the defect-area statistics from Phase 1. Reporting only the best category.

---

## 4. Phase 3 Prompt: Model comparison and the unified experiment

**Objective.** Answer research questions 1 and 2 with measured numbers and choose a production model per category.

**Tasks.**

1. Add `EfficientAD` as a plugin and run it class-separated on all 7 categories, using identical splits, metrics and calibration as Phase 2.
2. Add Dinomaly if feasible. Check whether the installed anomalib supports it; if not, tell me and propose using the official repository wrapped in the same plugin interface.
3. Run the **unified multi-class** experiment: one model trained on the `train` images of all 7 categories, using UniAD and/or Dinomaly in multi-class mode. Predictions must still be evaluated per category. Do not give the unified model category-specific tuning that the separate models do not also get.
4. Build a comparison table: rows are categories, columns are models and modes (separate vs unified), values are I-AUROC, P-AUROC, AUPRO, latency, memory.
5. Answer research question 1 directly: does class-separated training win, by how much, in which categories, and where is the gap small or reversed?
6. Propose a model-selection rule (for example, best AUPRO subject to latency under a stated limit and I-AUROC not below the baseline) and apply it to choose one production model per category. Record the decision in `configs/models.yaml`.

**Deliverables.** Comparison table, selection decision, written analysis in `reports/phase3_comparison.md`.

**Acceptance criteria.** All models share the same splits and metric code. Hyperparameter effort is comparable across models and documented. Selection is justified by numbers.

**Pitfalls.** Unequal tuning effort. Averaging metrics across categories in a way that hides weak ones (always show per-category values). Comparing against paper numbers using val-only results.

---

## 5. Phase 4 Prompt: YOLO segmentation

**Objective.** Train a binary defect-segmentation model and measure whether it adds value over anomaly heatmaps (research question 3).

**Background decisions.** Masks do not distinguish defect types, so use a single class named `anomaly`. HSS-IAD defects are subtle and often tiny. Because the supervised model needs real anomalies and `test` must stay locked, do **not** change the existing `split` column. Instead, add a new column `fold` that divides the `val` anomalies (grouped by `dup_group`) into 5 cross-validation folds. Train on 4 folds, validate on 1, and rotate.

**Tasks.**

1. Analyse mask sizes first. Report, per category, how many masks are smaller than a stated pixel area at the chosen input resolution. Decide on resolution or tiling accordingly, and tell me the reasoning.
2. Write a converter from masks to YOLO segmentation polygons (single class). Handle multiple connected components, holes and degenerate polygons. Verify with a visual round-trip: polygon back to mask, then compare to the original.
3. Train the YOLO segmentation model (Ultralytics, check the installed version) on the cross-validation folds. Wrap it as a plugin behind the common interface.
4. **Synthetic track (ablation):** generate synthetic anomalies on normal `train` images, using CutPaste or Perlin-style noise restricted to the foreground mask for the casting categories. The four texture categories have no foreground masks, so apply the generator over the whole image or exclude them, and tell me which you chose and why. Train YOLO on these and compare against the real-anomaly model.
5. Metrics: mask IoU and Dice, pixel recall, image-level detection recall, and false positives on normal images, per category.
6. Verdict: does YOLO beat or complement PatchCore heatmaps for localization? Say so plainly, including where it fails.

**Deliverables.** Converter, trained models with metadata, per-category metric table, comparison of real versus synthetic training, and a short verdict in `reports/phase4_yolo.md`.

**Acceptance criteria.** No `test` image is used for training, validation or tuning. The `fold` column is saved in the manifest. Polygon round-trip error is reported.

**Pitfalls.** Training and validating on near-duplicates of each other. Downscaling until tiny defects vanish. Reporting image-level recall without false-positive rate. Presenting Track B numbers as comparable to the paper.

---

## 6. Phase 5 Prompt: OpenCV geometry

**Objective.** Add a classical geometry branch for the three casting categories only, and measure whether it reduces false positives (research question 4).

**Tasks.**

1. Restrict to `Casting_class1`, `Casting_class2`, `Casting_class3`. Raise a clear error if called for a texture category.
2. First inspect the images and the `DISthresh` foreground masks. Tell me what geometry the parts actually have (outline, holes, symmetry) before choosing features. Do not assume holes exist.
3. Extract the part contour from the foreground mask (or segment it if absent). Compute features: area, perimeter, bounding shape, solidity, circularity, hu moments, and hole count and positions where applicable.
4. Align each image to a reference pose if rotation or shift varies, and say how you verified the alignment.
5. Calibrate tolerances on **normal** `train` images only (for example mean plus or minus k standard deviations, with k a config value), then evaluate on `val`.
6. Return a `PredictionResult` with a geometry deviation score and per-feature flags in `metadata`.
7. Measure: how many PatchCore false alarms on `val` normals does geometry correctly suppress, and how many true defects does it wrongly suppress?

**Deliverables.** `inspector/geometry/` module, per-category tolerance configs, results in `reports/phase5_geometry.md`.

**Acceptance criteria.** Tolerances come from normal images only. The report shows both benefits (false positives removed) and costs (defects missed).

**Pitfalls.** Forcing geometry on textures. Tolerances so tight that normal parts fail. Treating surface defects (scratches, pits) as geometric ones; geometry mainly catches shape and placement errors.

---

## 7. Phase 6 Prompt: Decision fusion

**Objective.** Combine the three branches into one verdict with reason codes, and quantify the effect (research question 5).

**Inputs.** Outputs of the chosen anomaly model, YOLO, and geometry (castings only), calibrated per category on `val`.

**Tasks.**

1. Define normalized inputs: anomaly score relative to its calibrated threshold, anomaly-map peak value and area above threshold, YOLO mask area and confidence, geometry deviation (castings only).
2. Implement **version 1, rule-based fusion** in `inspector/fusion/rules.py`, configured by YAML. Logic: strong anomaly or sufficient YOLO mask area gives ANOMALOUS; all low gives NORMAL; borderline scores or branch disagreement give REVIEW.
3. Implement reason codes such as `ANOM_SCORE_HIGH`, `SEG_REGION_FOUND`, `GEOM_OUT_OF_TOL`, `BRANCHES_DISAGREE`, `SCORE_BORDERLINE`. Every verdict must list its reason codes.
4. Implement **version 2, learned fusion** (logistic regression or a small decision tree) trained on `val` with cross-validation, and compare it with the rules.
5. Sweep thresholds and report, for each setting: false-acceptance rate (defects passed as normal), false-rejection rate (normals flagged), and review rate.
6. Ablation table: anomaly only, plus YOLO, plus geometry, all branches, per category.
7. Handle missing branches gracefully (textures have no geometry branch).

**Deliverables.** Fusion module, a fusion config per category, ablation and sweep results in `reports/phase6_fusion.md`.

**Acceptance criteria.** All tuning uses `val` only. Verdicts are deterministic for the same inputs. The review rate is reported alongside error rates, since a high review rate can hide poor accuracy.

**Pitfalls.** Tuning thresholds and reporting on the same data. Letting REVIEW absorb most uncertain cases without reporting it. Overfitting a learned fusion model on small `val` sets.

---

## 8. Phase 7 Prompt: Backend and frontend

**Objective.** Wrap the validated pipeline in a usable application.

**Tasks.**

1. **Backend (FastAPI):** endpoints `POST /inspect` (image plus category), `GET /inspections`, `GET /inspections/{id}`, `POST /review` (confirm or override a verdict), `GET /models`, `GET /reports`. Load models once at startup from `artifacts/` through a registry loader. Reject unknown categories and invalid images with clear errors.
2. **Response schema:** verdict, score, per-branch outputs, reason codes, model versions, thresholds used, heatmap and mask overlay URLs, latency.
3. **Persistence:** PostgreSQL tables for inspections, reviews and model runs; an object store (local folder or S3-compatible) for images and overlays. Reviewer overrides are logged and never delete the original verdict.
4. **Frontend (React):** upload or camera input, category picker, result view with heatmap and mask overlays and reason codes, inspection history with filters, and a review queue for REVIEW and overridden items.
5. **Reports:** PDF and CSV export of inspections.
6. **Deployment:** Docker Compose for API, database and frontend, with environment-based configuration.
7. Optional: a category classifier (for example kNN on pretrained features) so the category picker can be automatic; keep manual selection as the default and fallback.

**Acceptance criteria.** The service runs without any training code. An end-to-end test uploads an image and returns the schema above. Model version and thresholds are stored with every inspection.

**Pitfalls.** Loading models per request. Hard-coding thresholds. Storing images without a retention or size plan. Showing raw scores without context to reviewers.

---

## 9. Phase 8 Prompt: Final validation

**Objective.** Produce the final, honest numbers on the locked `test` split.

**Tasks.**

1. Freeze all configs, thresholds and artifacts. Record hashes. State in the report that `test` has not been used before this step.
2. Run the frozen pipeline on `test` exactly once. Report per-category: I-AUROC, P-AUROC, AUPRO, FAR, FRR, review rate, and Track A (unsupervised) separately from Track B (hybrid).
3. Report the ablations (anomaly only, plus YOLO, plus geometry, all) and the separate-versus-unified comparison on `test`.
4. Measure latency and memory on CPU and GPU, end to end through the API.
5. Write a failure analysis: the missed defects and false alarms, with example images, likely causes (defect size, contrast, lighting, near-normal texture) and which categories are weakest.
6. Run an end-to-end demonstration from upload to dashboard to reviewer override to exported report.
7. Write conclusions answering each research question with evidence, and a limitations section.

**Acceptance criteria.** No parameter was changed after seeing `test` results. Numbers are compared with the paper only for Track A under comparable protocol, with the difference in protocol stated.

---

## 10. Handoff Summary Prompt (use at the end of every phase)

Summarize the current state of the project so a fresh AI session can continue without any other context. Include:

1. Phases completed and their acceptance status.
2. Final file tree with a one-line purpose per file.
3. Library versions and environment details.
4. Key decisions made and why (resolutions, model choices, thresholds policy, split decisions).
5. The latest metrics tables, verbatim.
6. Known issues, risks and open questions.
7. The exact next phase and its first three actions.

Keep it factual. Do not include any claim you have not verified in this session.

---

## 11. Optional review prompt (use after any phase)

Act as a skeptical reviewer of the work above. Check for: data leakage between `train`, `val` and `test`; thresholds calibrated on the wrong data; metrics computed on the wrong split; inconsistent tuning effort between models; resolutions that hide small defects; hard-coded values that should be in config; missing reproducibility metadata; claims not supported by the numbers. List each finding with severity and a concrete fix.
