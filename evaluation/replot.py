"""Member 4: re-draws the robustness and reliability figures from saved outputs (no model needed).
Usage:  python -m evaluation.replot"""
from pathlib import Path
import matplotlib
import numpy as np
import pandas as pd
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = Path(__file__).resolve().parent / "outputs"
CLASSES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]
COLOURS = dict(E1="#4C72B0", E2="#DD8452", E3="#55A868", E4="#C44E52")

d = pd.read_csv(OUT / "robustness.csv")
short = {"Clean (original test images)": "Clean", "Darker: brightness x0.6": "Darker\n(x0.6)",
         "Much darker: brightness x0.35": "Much darker\n(x0.35)", "Under-exposed: gamma 2.0": "Under-exposed\n(gamma 2)",
         "Over-exposed: brightness x1.4": "Over-exposed\n(x1.4)", "Low contrast x0.5": "Low contrast\n(x0.5)",
         "Warm indoor colour cast": "Warm colour\ncast", "Gaussian blur sigma 2": "Blur\n(sigma 2)",
         "Gaussian noise sigma 20": "Noise\n(sigma 20)", "JPEG quality 15": "JPEG\n(quality 15)"}
pivot = d.pivot(index="condition", columns="experiment", values="accuracy").loc[list(short)]
fig, ax = plt.subplots(figsize=(11, 4.2))
x = np.arange(len(short)); w = 0.2
for i, key in enumerate(["E1", "E2", "E3", "E4"]):
    ax.bar(x + (i - 1.5) * w, pivot[key], w, label=key, color=COLOURS[key])
ax.set_xticks(x, list(short.values()), fontsize=8)
ax.set_ylabel("Test accuracy"); ax.set_ylim(0, 1); ax.grid(axis="y", alpha=0.3); ax.legend(ncol=4, fontsize=8)
ax.set_title("Accuracy on the 381 test images under simulated campus photo conditions (no retraining)", fontsize=10)
fig.tight_layout(); fig.savefig(OUT / "fig_robustness.png", dpi=150); plt.close(fig)

fig, axes = plt.subplots(1, 4, figsize=(13, 3.5), sharey=True)
cal = pd.read_csv(OUT / "calibration.csv").set_index("experiment")
edges = np.linspace(0, 1, 11)
for ax, e in zip(axes, ["E1", "E2", "E3", "E4"]):
    p = pd.read_csv(ROOT / "results" / e / "predictions.csv")
    conf, correct = p.confidence.to_numpy(), p.correct.to_numpy()
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            ax.bar(lo, correct[m].mean(), width=0.1, align="edge", edgecolor="black", color="#4C72B0")
            ax.text(lo + 0.05, min(correct[m].mean(), 0.9) + 0.03, f"n={m.sum()}", ha="center", fontsize=6.5)
    ax.plot([0, 1], [0, 1], "--", color="grey")
    ax.set_title(f"{e} (ECE {cal.loc[e, 'ece']:.3f})", fontsize=10)
    ax.set_xlabel("Predicted confidence"); ax.set_xlim(0, 1); ax.set_ylim(0, 1.05); ax.grid(alpha=0.3)
axes[0].set_ylabel("Observed accuracy")
fig.suptitle("Reliability diagrams on the test set (bars: accuracy of the images in each confidence bin; dashed: perfect calibration)", fontsize=9)
fig.tight_layout(); fig.savefig(OUT / "fig_reliability.png", dpi=150); plt.close(fig)
print("done")
