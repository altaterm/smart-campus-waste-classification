"""Member 4: statistical comparison of E1-E4 from the saved test-set predictions (no retraining).

Outputs (evaluation/outputs/):
  bootstrap_ci.csv        95% bootstrap confidence intervals for accuracy and macro F1
  pairwise_tests.csv      McNemar exact test + paired-bootstrap CI of the macro-F1 difference for each comparison
  calibration.csv         expected calibration error (ECE), Brier score, mean confidence
  confused_pairs.csv      most frequent class confusions per experiment
  error_overlap.csv       how many test images are misclassified by 0..4 models
  generalisation_gap.csv  train vs validation accuracy at the best epoch
  fig_reliability.png     reliability diagrams
  fig_bootstrap_ci.png    accuracy / macro F1 with 95% CI
Usage:  python -m evaluation.stats_analysis
"""
import json
from itertools import combinations
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import f1_score

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
OUT = Path(__file__).resolve().parent / "outputs"
OUT.mkdir(parents=True, exist_ok=True)
EXPERIMENTS = ["E1", "E2", "E3", "E4"]
CLASSES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]
N_BOOT = 5000
rng = np.random.default_rng(42)


def load(e):
    df = pd.read_csv(RESULTS / e / "predictions.csv")
    y = df.true_label.map(CLASSES.index).to_numpy()
    p = df[[f"p_{c}" for c in CLASSES]].to_numpy()
    return df, y, p


frames, Y, P = {}, None, {}
for e in EXPERIMENTS:
    df, y, p = load(e)
    frames[e], P[e] = df, p
    if Y is None:
        Y, images = y, df.image.tolist()
    assert df.image.tolist() == images, "test images must be in the same order in every experiment"
pred = {e: P[e].argmax(1) for e in EXPERIMENTS}
n = len(Y)

# ---------------------------------------------------------------- bootstrap CIs (same resamples for every model)
idx = rng.integers(0, n, size=(N_BOOT, n))


def macro_f1(y, yhat):
    return f1_score(y, yhat, average="macro", labels=range(6), zero_division=0)


boot = {e: dict(acc=np.empty(N_BOOT), f1=np.empty(N_BOOT)) for e in EXPERIMENTS}
for b in range(N_BOOT):
    yb = Y[idx[b]]
    for e in EXPERIMENTS:
        pb = pred[e][idx[b]]
        boot[e]["acc"][b] = (pb == yb).mean()
        boot[e]["f1"][b] = macro_f1(yb, pb)

rows = []
for e in EXPERIMENTS:
    rows.append(dict(experiment=e, accuracy=(pred[e] == Y).mean(),
                     acc_lo=np.percentile(boot[e]["acc"], 2.5), acc_hi=np.percentile(boot[e]["acc"], 97.5),
                     macro_f1=macro_f1(Y, pred[e]),
                     f1_lo=np.percentile(boot[e]["f1"], 2.5), f1_hi=np.percentile(boot[e]["f1"], 97.5)))
ci = pd.DataFrame(rows)
ci.to_csv(OUT / "bootstrap_ci.csv", index=False)

# ---------------------------------------------------------------- pairwise tests
pairs = [("E1", "E2"), ("E2", "E3"), ("E3", "E4"), ("E1", "E4")]
rows = []
for a, b in pairs:
    ca, cb = pred[a] == Y, pred[b] == Y
    only_a, only_b = int((ca & ~cb).sum()), int((~ca & cb).sum())
    p_value = binomtest(only_a, only_a + only_b, 0.5).pvalue if only_a + only_b else 1.0
    diff = boot[b]["f1"] - boot[a]["f1"]
    rows.append(dict(comparison=f"{a} vs {b}", acc_a=ca.mean(), acc_b=cb.mean(), acc_diff=cb.mean() - ca.mean(),
                     only_a_correct=only_a, only_b_correct=only_b, mcnemar_exact_p=p_value,
                     f1_diff=macro_f1(Y, pred[b]) - macro_f1(Y, pred[a]),
                     f1_diff_lo=np.percentile(diff, 2.5), f1_diff_hi=np.percentile(diff, 97.5),
                     prob_b_better_f1=(diff > 0).mean()))
tests = pd.DataFrame(rows)
tests.to_csv(OUT / "pairwise_tests.csv", index=False)

# ---------------------------------------------------------------- calibration
def ece(probs, y, bins=10):
    conf, yhat = probs.max(1), probs.argmax(1)
    edges = np.linspace(0, 1, bins + 1)
    total, out = 0.0, []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            gap = abs((yhat[m] == y[m]).mean() - conf[m].mean())
            total += m.mean() * gap
            out.append((lo, hi, m.sum(), (yhat[m] == y[m]).mean(), conf[m].mean()))
    return total, out


rows, diagrams = [], {}
for e in EXPERIMENTS:
    value, bins = ece(P[e], Y)
    onehot = np.eye(6)[Y]
    rows.append(dict(experiment=e, ece=value, brier=((P[e] - onehot) ** 2).sum(1).mean(),
                     mean_confidence=P[e].max(1).mean(), accuracy=(pred[e] == Y).mean(),
                     mean_conf_correct=P[e].max(1)[pred[e] == Y].mean(),
                     mean_conf_wrong=P[e].max(1)[pred[e] != Y].mean()))
    diagrams[e] = bins
pd.DataFrame(rows).to_csv(OUT / "calibration.csv", index=False)

fig, axes = plt.subplots(1, 4, figsize=(13, 3.4), sharey=True)
for ax, e in zip(axes, EXPERIMENTS):
    lo = np.array([b[0] for b in diagrams[e]]); acc = np.array([b[3] for b in diagrams[e]])
    ax.bar(lo, acc, width=0.1, align="edge", edgecolor="black", color="#4C72B0", label="accuracy in bin")
    ax.plot([0, 1], [0, 1], "--", color="grey", label="perfect calibration")
    ax.set_title(f"{e} (ECE {rows[EXPERIMENTS.index(e)]['ece']:.3f})", fontsize=10)
    ax.set_xlabel("Predicted confidence")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.grid(alpha=0.3)
axes[0].set_ylabel("Observed accuracy")
axes[0].legend(fontsize=7, loc="upper left")
fig.tight_layout(); fig.savefig(OUT / "fig_reliability.png", dpi=150); plt.close(fig)

# ---------------------------------------------------------------- bootstrap CI figure
fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))
for ax, (col, lo, hi, label) in zip(axes, [("accuracy", "acc_lo", "acc_hi", "Test accuracy"),
                                           ("macro_f1", "f1_lo", "f1_hi", "Test macro F1")]):
    x = np.arange(4)
    ax.errorbar(x, ci[col], yerr=[ci[col] - ci[lo], ci[hi] - ci[col]], fmt="o", capsize=6, color="#C44E52")
    for xi, v in zip(x, ci[col]):
        ax.annotate(f"{v:.3f}", (xi, v), textcoords="offset points", xytext=(10, -3), fontsize=8)
    ax.set_xticks(x, EXPERIMENTS); ax.set_ylabel(label); ax.set_ylim(0.7, 1.0); ax.grid(alpha=0.3)
fig.suptitle("Point estimates with 95% bootstrap confidence intervals (5,000 resamples of the 381 test images)", fontsize=9)
fig.tight_layout(); fig.savefig(OUT / "fig_bootstrap_ci.png", dpi=150); plt.close(fig)

# ---------------------------------------------------------------- confused pairs and error overlap
rows = []
for e in EXPERIMENTS:
    cm = pd.read_csv(RESULTS / e / "confusion_matrix.csv", index_col=0).to_numpy()
    for i, j in combinations(range(6), 2):
        rows.append(dict(experiment=e, pair=f"{CLASSES[i]}-{CLASSES[j]}", a_as_b=int(cm[i, j]), b_as_a=int(cm[j, i]),
                         total=int(cm[i, j] + cm[j, i])))
conf = pd.DataFrame(rows).sort_values(["experiment", "total"], ascending=[True, False])
conf.to_csv(OUT / "confused_pairs.csv", index=False)

wrong = np.stack([pred[e] != Y for e in EXPERIMENTS])
overlap = pd.Series(wrong.sum(0)).value_counts().sort_index()
overlap.rename_axis("models_wrong").rename("images").to_csv(OUT / "error_overlap.csv")
hard = [images[i] for i in np.where(wrong.all(0))[0]]
(OUT / "hard_images.json").write_text(json.dumps(hard, indent=1))

# E4 error break-down by confidence
e4 = frames["E4"]
e4_wrong = e4[~e4.correct]

# ---------------------------------------------------------------- generalisation gap at best epoch
rows = []
for e in EXPERIMENTS:
    h = pd.read_csv(RESULTS / e / "history.csv")
    best = json.loads((RESULTS / e / "training_summary.json").read_text())["best_epoch"]
    r = h[h.epoch == best].iloc[0]
    rows.append(dict(experiment=e, best_epoch=best, train_acc=r.train_acc, val_acc=r.val_acc,
                     gap=r.train_acc - r.val_acc, train_loss=r.train_loss, val_loss=r.val_loss))
pd.DataFrame(rows).to_csv(OUT / "generalisation_gap.csv", index=False)

pd.set_option("display.width", 200)
print(ci.round(4).to_string(index=False)); print()
print(tests.round(4).to_string(index=False)); print()
print(pd.read_csv(OUT / "calibration.csv").round(4).to_string(index=False)); print()
print(conf.groupby("experiment").head(4).to_string(index=False)); print()
print(overlap.to_string()); print("all-four-wrong:", hard); print()
print(e4_wrong[["image", "true_label", "predicted_label", "confidence"]].to_string(index=False)); print()
print(pd.read_csv(OUT / "generalisation_gap.csv").round(4).to_string(index=False))
