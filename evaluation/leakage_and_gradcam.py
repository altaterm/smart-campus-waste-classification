"""Member 4: (1) near-duplicate check between the test and training sets, (2) Grad-CAM figures for error analysis.

(1) Section 4.5 notes that TrashNet often has several photos of the same object, so near-duplicates may sit in both
    the training and the test set and inflate test scores. Each image is embedded with the frozen ImageNet
    MobileNetV2 backbone (the E3 checkpoint's backbone is never trained, so these are plain ImageNet features,
    independent of the waste labels). For every test image the cosine similarity to its most similar training
    image is recorded, and accuracy is compared between test images with and without a close training match.
(2) Grad-CAM (same implementation as the prototype) on correct and misclassified E4 test images.

Outputs (evaluation/outputs/): nearest_train.csv, leakage_summary.csv, fig_near_duplicates.png,
fig_similarity_vs_accuracy.png, fig_gradcam_errors.png
Usage:  python -m evaluation.leakage_and_gradcam
"""
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import torch
from PIL import Image

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.data import DATA_DIR, build_transform, load_split  # noqa: E402
from src.engine import RESULTS_DIR  # noqa: E402
from src.evaluate import load_trained  # noqa: E402
from src.experiments import EXPERIMENTS  # noqa: E402
from prototype.classifier import WasteClassifier  # noqa: E402

OUT = Path(__file__).resolve().parent / "outputs"
OUT.mkdir(parents=True, exist_ok=True)
THRESHOLD = 0.90  # chosen by visual inspection of pairs around this value (see fig_near_duplicates.png)


@torch.no_grad()
def embed(model, paths):
    transform = build_transform("imagenet")
    feats = []
    for start in range(0, len(paths), 64):
        batch = torch.stack([transform(np.array(Image.open(p).convert("RGB"))) for p in paths[start:start + 64]])
        f = model.features(batch).mean(dim=(2, 3))
        feats.append(torch.nn.functional.normalize(f, dim=1).numpy())
    return np.concatenate(feats)


def near_duplicates():
    backbone = load_trained(EXPERIMENTS["E3"], torch.device("cpu"))
    train, test = load_split("train"), load_split("test")
    ft, fs = embed(backbone, train.path.tolist()), embed(backbone, test.path.tolist())
    sim = fs @ ft.T
    best = sim.argmax(1)
    nearest = pd.DataFrame(dict(image=test.processed_path, label=test.label, nearest_train=train.processed_path.iloc[best].values,
                                nearest_label=train.label.iloc[best].values, similarity=sim.max(1)))
    for key in ["E1", "E2", "E3", "E4"]:
        preds = pd.read_csv(RESULTS_DIR / key / "predictions.csv")
        assert preds.image.tolist() == nearest.image.tolist()
        nearest[f"correct_{key}"] = preds.correct.values
    nearest.to_csv(OUT / "nearest_train.csv", index=False)

    rows = []
    for name, mask in [("all test images", np.ones(len(nearest), bool)),
                       (f"close training match (similarity >= {THRESHOLD})", nearest.similarity >= THRESHOLD),
                       (f"no close match (similarity < {THRESHOLD})", nearest.similarity < THRESHOLD)]:
        sub = nearest[mask]
        rows.append(dict(subset=name, images=len(sub), share=len(sub) / len(nearest),
                         same_label_as_match=(sub.label == sub.nearest_label).mean(),
                         **{f"acc_{k}": sub[f"correct_{k}"].mean() for k in ["E1", "E2", "E3", "E4"]}))
    # quartiles of similarity
    nearest["sim_quartile"] = pd.qcut(nearest.similarity, 4, labels=["Q1 (least similar)", "Q2", "Q3", "Q4 (most similar)"])
    for q, sub in nearest.groupby("sim_quartile", observed=True):
        rows.append(dict(subset=f"similarity {q} [{sub.similarity.min():.2f}-{sub.similarity.max():.2f}]",
                         images=len(sub), share=len(sub) / len(nearest),
                         same_label_as_match=(sub.label == sub.nearest_label).mean(),
                         **{f"acc_{k}": sub[f"correct_{k}"].mean() for k in ["E1", "E2", "E3", "E4"]}))
    summary = pd.DataFrame(rows)
    summary.to_csv(OUT / "leakage_summary.csv", index=False)

    # pairs figure: highest similarity, and pairs just above / below the threshold
    ordered = nearest.sort_values("similarity", ascending=False).reset_index(drop=True)
    picks = list(ordered.index[:3])
    above = ordered[ordered.similarity >= THRESHOLD].tail(2).index.tolist()
    below = ordered[ordered.similarity < THRESHOLD].head(2).index.tolist()
    picks += above + below
    fig, axes = plt.subplots(2, len(picks), figsize=(2.2 * len(picks), 4.8))
    for col, i in enumerate(picks):
        r = ordered.loc[i]
        axes[0, col].imshow(Image.open(DATA_DIR / r.image)); axes[0, col].set_title(f"test: {r.label}\nsim {r.similarity:.3f}", fontsize=8)
        axes[1, col].imshow(Image.open(DATA_DIR / r.nearest_train)); axes[1, col].set_title(f"nearest train: {r.nearest_label}", fontsize=8)
        for ax in axes[:, col]:
            ax.axis("off")
    fig.suptitle("Test images (top) and their most similar training image (bottom); left: highest similarity, "
                 f"right: just above / below {THRESHOLD}", fontsize=9)
    fig.tight_layout(); fig.savefig(OUT / "fig_near_duplicates.png", dpi=130); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 3.4))
    ax.hist(nearest.similarity, bins=40, color="#4C72B0", edgecolor="white")
    ax.axvline(THRESHOLD, color="#C44E52", linestyle="--", label=f"threshold {THRESHOLD}")
    ax.set_xlabel("Cosine similarity to the most similar training image"); ax.set_ylabel("Test images")
    ax.legend(fontsize=8); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(OUT / "fig_similarity_hist.png", dpi=150); plt.close(fig)

    pd.set_option("display.width", 220)
    print(summary.round(3).to_string(index=False))
    print(ordered.head(15)[["image", "nearest_train", "similarity"]].to_string(index=False))
    print(ordered[(ordered.similarity > THRESHOLD - 0.03) & (ordered.similarity < THRESHOLD + 0.03)][["image", "nearest_train", "similarity"]].head(20).to_string(index=False))


def gradcam_figure():
    clf = WasteClassifier()
    preds = pd.read_csv(RESULTS_DIR / "E4" / "predictions.csv")
    test = load_split("test")
    raw = dict(zip(test.processed_path, test.filepath))
    wrong = preds[~preds.correct].sort_values("confidence", ascending=False)
    right = preds[preds.correct]
    chosen = list(wrong.head(5).itertuples()) + [next(right[right.true_label == c].itertuples()) for c in ["glass", "metal", "trash"]]
    columns = 4
    fig, axes = plt.subplots(4, columns, figsize=(2.6 * columns, 10.4))
    for k, r in enumerate(chosen):
        top, bottom = axes[2 * (k // columns), k % columns], axes[2 * (k // columns) + 1, k % columns]
        with Image.open(DATA_DIR / "raw" / raw[r.image]) as photo:
            pred = clf.classify(photo)
            top.imshow(photo.convert("RGB"))
        bottom.imshow(pred.heatmap)
        status = "WRONG" if pred.label != r.true_label else "correct"
        top.set_title(f"true: {r.true_label}\npred: {pred.label} ({pred.confidence:.2f})", fontsize=9,
                      color="#C44E52" if status == "WRONG" else "black")
        bottom.set_title(f"Grad-CAM ({status})", fontsize=9)
    for ax in axes.ravel():
        ax.axis("off")
    fig.suptitle("Grad-CAM of the final model (E4): five most confident errors, then three correct predictions", fontsize=9)
    fig.tight_layout(); fig.savefig(OUT / "fig_gradcam_errors.png", dpi=130); plt.close(fig)


if __name__ == "__main__":
    near_duplicates()
    gradcam_figure()
