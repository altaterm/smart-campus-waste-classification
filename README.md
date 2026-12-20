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

## Credits

TrashNet dataset: G. Thung and M. Yang, https://github.com/garythung/trashnet. MobileNetV2 ImageNet weights
from torchvision. Dataset preparation scripts in `preprocessing/` written by Member 2 of the group.
