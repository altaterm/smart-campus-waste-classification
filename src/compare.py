"""Collect every evaluated experiment into results/summary.csv, results/summary.md and comparison plots.

Usage:  python -m src.compare
"""
import json

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .engine import RESULTS_DIR  # noqa: E402
from .experiments import EXPERIMENTS  # noqa: E402

COLUMNS = ["experiment", "title", "train_images", "total_params", "trainable_params", "epochs_run", "best_epoch",
           "training_minutes", "accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_f1",
           "val_accuracy", "latency_ms_cpu", "latency_ms_gpu", "checkpoint_mb"]


def collect() -> pd.DataFrame:
    rows = []
    for key in EXPERIMENTS:
        folder = RESULTS_DIR / key
        if not (folder / "metrics.json").exists():
            continue
        row = json.loads((folder / "training_summary.json").read_text())
        row.update(json.loads((folder / "metrics.json").read_text()))
        row["training_minutes"] = row["training_seconds"] / 60
        rows.append(row)
    return pd.DataFrame(rows).reindex(columns=COLUMNS)


def per_class_f1() -> pd.DataFrame:
    table = {}
    for key in EXPERIMENTS:
        path = RESULTS_DIR / key / "classification_report.csv"
        if path.exists():
            report = pd.read_csv(path, index_col=0)
            table[key] = report["f1-score"].drop(["accuracy", "macro avg", "weighted avg"])
    return pd.DataFrame(table)


def plot_validation_curves(keys: list[str]) -> None:
    fig, (loss_ax, f1_ax) = plt.subplots(1, 2, figsize=(11, 3.8))
    for key in keys:
        history = pd.read_csv(RESULTS_DIR / key / "history.csv")
        loss_ax.plot(history.epoch, history.val_loss, label=key)
        f1_ax.plot(history.epoch, history.val_macro_f1, label=key)
    loss_ax.set_ylabel("Validation loss")
    f1_ax.set_ylabel("Validation macro F1")
    for ax in (loss_ax, f1_ax):
        ax.set_xlabel("Epoch")
        ax.grid(alpha=0.3)
        ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "comparison_validation_curves.png", dpi=150)
    plt.close(fig)


def plot_per_class_f1(table: pd.DataFrame) -> None:
    ax = table.plot.bar(figsize=(9, 4), rot=0, width=0.8)
    ax.set_ylabel("Test F1-score")
    ax.set_ylim(0, 1)
    ax.grid(axis="y", alpha=0.3)
    ax.set_title("Per-class test F1-score by experiment")
    ax.figure.tight_layout()
    ax.figure.savefig(RESULTS_DIR / "comparison_per_class_f1.png", dpi=150)
    plt.close(ax.figure)


if __name__ == "__main__":
    summary = collect()
    summary.to_csv(RESULTS_DIR / "summary.csv", index=False)
    class_f1 = per_class_f1()
    class_f1.to_csv(RESULTS_DIR / "per_class_f1.csv")
    (RESULTS_DIR / "summary.md").write_text(
        "## Test-set comparison\n\n" + summary.round(4).to_markdown(index=False)
        + "\n\n## Per-class test F1\n\n" + class_f1.round(3).to_markdown() + "\n", encoding="utf-8")
    plot_validation_curves(summary.experiment.tolist())
    plot_per_class_f1(class_f1)
    print(summary.round(4).to_string(index=False))
    print(class_f1.round(3).to_string())
