# Smart Campus Waste Classification — model development

WQF7006 Computer Vision and Image Processing group project (Track 2: Smart Campus Facilities & Student
Convenience). This repository holds the model development part (Member 3): a custom CNN baseline and a
MobileNetV2 transfer-learning model, trained and compared on the TrashNet dataset prepared by Member 2.

## The four experiments

| Key | Model | Training data | What the comparison isolates |
|-----|-------|---------------|------------------------------|
| E1 | Custom CNN from scratch (baseline) | original training split (1,765) | — |
| E2 | Same custom CNN | augmented, class-balanced split (2,484) | effect of augmentation/balancing (E1 vs E2) |
| E3 | MobileNetV2, ImageNet weights, backbone frozen | augmented split | transfer learning vs training from scratch (E2 vs E3) |
| E4 | MobileNetV2 fine-tuned: starts from E3, last blocks unfrozen, LR 1e-4 | augmented split | effect of fine-tuning (E3 vs E4) |

Splits (70/15/15, stratified, seed 42), input size (224×224), loss (cross-entropy), optimiser (Adam),
LR schedule and early stopping (validation loss) are identical in every run. The test set is only used
by `src/evaluate.py` after training.

## Setup (Windows PowerShell)

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Drop `--index-url ...` to install the CPU-only build if there is no NVIDIA GPU (training is slower but works).

**Data:** unzip the group's `Dataset and Image Process_Group 2.zip` and copy its `data/` folder into this
repository's root, so that `data/splits/train.csv` exists. The data is not committed (≈115 MB).
`preprocessing/` contains Member 2's scripts that produced it (`prepare_dataset.py`) and a checker:

```powershell
.\.venv\Scripts\python.exe preprocessing\verify_dataset.py
```

## Run

```powershell
.\.venv\Scripts\python.exe -m pytest -q          # fast wiring checks, no training
.\run_all.ps1                                     # train + evaluate E1..E4, then compare
```

Or one experiment at a time:

```powershell
.\.venv\Scripts\python.exe -m src.train --experiment E1
.\.venv\Scripts\python.exe -m src.evaluate --experiment E1
.\.venv\Scripts\python.exe -m src.compare
```

E4 needs E3's checkpoint, so train E3 first. `.\.venv\Scripts\python.exe -m src.benchmark` re-times all
trained models back to back (FP32, batch 1, 4 CPU threads, median of 5 interleaved rounds); these are the
latencies reported, and `run_all.ps1` runs it before `src.compare`.

**Reproducibility:** seed 42 and deterministic cuDNN are used, but mixed-precision training on a GPU is not
bit-for-bit deterministic across hardware, so a rerun on another machine should match the reported numbers
closely (within about one percentage point), not exactly. Results reported in the group report were produced
on an NVIDIA GeForce MX450 (2 GB).

**Known limitation:** E1 and E2 reached their best validation loss at epoch 59 of 60 and E3 at 28 of 30, so
they stopped at the epoch budget rather than by early stopping; their scores are a lower bound.

## Outputs

- `models/<E>_best.pt` — best checkpoint (lowest validation loss), with class names and normalisation (not committed).
- `results/<E>/` — `history.csv`, `training_summary.json`, `metrics.json`, `classification_report.csv`,
  `confusion_matrix(.csv/.png)`, `confusion_matrix_normalised.png`, `training_curves.png`,
  `predictions.csv` (per-image probabilities), `misclassified.png`.
- `results/summary.csv|md`, `results/per_class_f1.csv`, `results/comparison_*.png` — cross-experiment comparison.

## Prototype app

A Gradio app that takes a photo of one waste item, runs the trained E4 model on it, and shows the material, the
matching recycling bin, the confidence for all six classes and a Grad-CAM heatmap of the areas that mattered.

```powershell
.\.venv\Scripts\python.exe -m prototype.app      # then open http://127.0.0.1:7860
```

It needs `models/E4_best.pt`, which is not committed: ask Member 3 for the file or train it with `run_all.ps1`.
Photos are processed on the computer running the app and its temporary copies are deleted within about two hours
while the app is running.

- Below 80% confidence the app says it is not sure. That level was chosen on the validation set, where the model
  answers 90% of photos and is right on 96.5% of them (test set: 89% and 96.2%).
- `python -m prototype.check_accuracy --split test` feeds the original 512x384 photos through the app's own code and
  confirms it reproduces the reported test accuracy (93.18%).
- The sample photos are one random test photo per class (`load_split("test").groupby("label").sample(1, random_state=42)`),
  plus `glass322`, a known mistake kept to demonstrate the "not sure" screen.
- Bin colours follow the common Malaysian scheme: blue for paper, brown for glass, orange for plastic and metal.

## Evaluation and error analysis (Member 4)

Further analysis of the four trained models for report Sections 8 and 9. Nothing is retrained and the test set is
never used for a training decision. Outputs are in `evaluation/outputs/`.

| Script | What it adds |
|--------|--------------|
| `evaluation/stats_analysis.py` | Bootstrap confidence intervals, McNemar tests between models, calibration (ECE), common confusions, train/validation gap. Uses only the saved predictions |
| `evaluation/robustness.py` | Accuracy of E1-E4 on test images made darker, brighter, blurred, noisy, compressed or colour-cast, and whether CLAHE or white balance recovers it |
| `evaluation/leakage_and_gradcam.py` | Near-duplicate check between test and training images, and Grad-CAM of E4's most confident errors |
| `evaluation/replot.py` | Redraws the robustness and reliability figures from the saved CSV files |

```powershell
.\.venv\Scripts\python.exe -m evaluation.stats_analysis   # about 1.5 min
.\.venv\Scripts\python.exe -m evaluation.robustness       # needs data/ and all four models
.\.venv\Scripts\python.exe -m evaluation.leakage_and_gradcam
```

Screenshots of the prototype for report Appendix E are in `docs/prototype_screenshots/`.

## Code layout

| File | Purpose |
|------|---------|
| `src/data.py` | Reads the split CSVs; `unit` ([0,1]) or `imagenet` (mean/std) normalisation |
| `src/models.py` | Custom CNN, MobileNetV2 builder, backbone freezing |
| `src/experiments.py` | The E1–E4 configurations |
| `src/engine.py` | Seeding, device, shared prediction loop |
| `src/train.py` | Training loop with mixed precision, LR scheduling, early stopping |
| `src/evaluate.py` | Test metrics, confusion matrices, latency, error images |
| `src/compare.py` | Summary table and comparison plots |
| `prototype/` | Gradio app: `app.py` (layout), `classifier.py` (model and heatmap), `views.py` (result panels), `bins.py` (bin rules) |

## Credits

TrashNet dataset: G. Thung and M. Yang, https://github.com/garythung/trashnet. MobileNetV2 ImageNet weights
from torchvision. Dataset preparation scripts in `preprocessing/` written by Member 2 of the group.
