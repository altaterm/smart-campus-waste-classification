"""Evaluate a trained experiment on the held-out test set and write metrics, figures and error lists.

Usage:  python -m src.evaluate --experiment E1
Outputs go to results/<experiment>/ (metrics.json, classification_report.csv, confusion matrices,
training curves, predictions.csv, misclassified.png).
"""
import argparse
import json
import time

import matplotlib
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             precision_recall_fscore_support)

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402  (backend must be set first)

from .data import build_transform, class_names, load_split, make_loader  # noqa: E402
from .engine import RESULTS_DIR, checkpoint_path, get_device, predict, set_seed  # noqa: E402
from .experiments import EXPERIMENTS, Experiment, build_model  # noqa: E402


def load_trained(experiment: Experiment, device: torch.device) -> torch.nn.Module:
    checkpoint = torch.load(checkpoint_path(experiment.key), map_location=device)
    model = build_model(experiment, len(checkpoint["class_names"]), pretrained=False).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    return model.eval()


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    metrics = dict(accuracy=accuracy_score(y_true, y_pred))
    for average in ("macro", "weighted"):
        p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, average=average, zero_division=0)
        metrics.update({f"{average}_precision": p, f"{average}_recall": r, f"{average}_f1": f})
    return metrics


@torch.no_grad()
def measure_latency_ms(model: torch.nn.Module, image: torch.Tensor, device: torch.device, runs: int = 50) -> float:
    """Median single-image latency, as one image at a time is what an app would send."""
    model = model.to(device).eval()
    batch = image.unsqueeze(0).to(device)
    for _ in range(10):  # warm-up: first calls include CUDA/cuDNN initialisation
        model(batch)
    timings = []
    for _ in range(runs):
        if device.type == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        model(batch)
        if device.type == "cuda":
            torch.cuda.synchronize()
        timings.append((time.perf_counter() - start) * 1000)
    return float(np.median(timings))


def plot_confusion(matrix: np.ndarray, names: list[str], title: str, path, normalised: bool) -> None:
    fig, ax = plt.subplots(figsize=(6, 5))
    values = matrix / matrix.sum(axis=1, keepdims=True) if normalised else matrix
    image = ax.imshow(values, cmap="Blues", vmin=0, vmax=1 if normalised else None)
    ax.set_xticks(range(len(names)), names, rotation=45, ha="right")
    ax.set_yticks(range(len(names)), names)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.set_title(title, fontsize=10)
    threshold = values.max() / 2
    for i in range(len(names)):
        for j in range(len(names)):
            text = f"{values[i, j]:.2f}" if normalised else str(matrix[i, j])
            ax.text(j, i, text, ha="center", va="center", fontsize=8,
                    color="white" if values[i, j] > threshold else "black")
    fig.colorbar(image, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_history(history: pd.DataFrame, title: str, path, best_epoch: int) -> None:
    fig, (loss_ax, acc_ax) = plt.subplots(1, 2, figsize=(10, 3.6))
    loss_ax.plot(history.epoch, history.train_loss, label="train")
    loss_ax.plot(history.epoch, history.val_loss, label="validation")
    loss_ax.set_ylabel("Cross-entropy loss")
    acc_ax.plot(history.epoch, history.train_acc, label="train")
    acc_ax.plot(history.epoch, history.val_acc, label="validation")
    acc_ax.set_ylabel("Accuracy")
    for ax in (loss_ax, acc_ax):
        ax.axvline(best_epoch, color="grey", linestyle="--", linewidth=1, label=f"best epoch ({best_epoch})")
        ax.set_xlabel("Epoch")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_misclassified(predictions: pd.DataFrame, path, limit: int = 24) -> None:
    wrong = predictions[~predictions.correct].sort_values("confidence", ascending=False).head(limit)
    if wrong.empty:
        return
    columns = 6
    rows = int(np.ceil(len(wrong) / columns))
    fig, axes = plt.subplots(rows, columns, figsize=(2.2 * columns, 2.5 * rows))
    for ax in np.atleast_1d(axes).ravel():
        ax.axis("off")
    for ax, row in zip(np.atleast_1d(axes).ravel(), wrong.itertuples()):
        ax.imshow(Image.open(row.path).convert("RGB"))
        ax.set_title(f"true: {row.true_label}\npred: {row.predicted_label} ({row.confidence:.2f})", fontsize=8)
    fig.suptitle("Misclassified test images (most confident errors first)", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def run(experiment: Experiment) -> dict:
    set_seed(42)
    device = get_device()
    names = class_names()
    out_dir = RESULTS_DIR / experiment.key
    model = load_trained(experiment, device)

    test_loader = make_loader("test", experiment.normalisation, batch_size=64, shuffle=False)
    y_true, probabilities, test_loss = predict(model, test_loader, device)
    y_pred = probabilities.argmax(1)

    metrics = dict(experiment=experiment.key, title=experiment.title, test_images=len(y_true),
                   test_loss=test_loss, **compute_metrics(y_true, y_pred))
    val_true, val_probabilities, _ = predict(model, make_loader("val", experiment.normalisation, 64, False), device)
    metrics["val_accuracy"] = accuracy_score(val_true, val_probabilities.argmax(1))

    sample = build_transform(experiment.normalisation)(Image.open(load_split("test").path[0]).convert("RGB"))
    metrics["latency_ms_cpu"] = measure_latency_ms(model, sample, torch.device("cpu"))
    if torch.cuda.is_available():
        metrics["latency_ms_gpu"] = measure_latency_ms(model, sample, torch.device("cuda"))
    checkpoint_bytes = checkpoint_path(experiment.key).stat().st_size
    metrics["checkpoint_mb"] = checkpoint_bytes / 1e6
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))

    report = classification_report(y_true, y_pred, target_names=names, output_dict=True, zero_division=0)
    pd.DataFrame(report).T.to_csv(out_dir / "classification_report.csv")

    matrix = confusion_matrix(y_true, y_pred, labels=range(len(names)))
    pd.DataFrame(matrix, index=names, columns=names).to_csv(out_dir / "confusion_matrix.csv")
    plot_confusion(matrix, names, f"{experiment.key}: {experiment.title}\n(test set, counts)",
                   out_dir / "confusion_matrix.png", normalised=False)
    plot_confusion(matrix, names, f"{experiment.key}: {experiment.title}\n(test set, row-normalised = recall)",
                   out_dir / "confusion_matrix_normalised.png", normalised=True)

    test_frame = load_split("test")
    predictions = pd.DataFrame(dict(path=test_frame.path, true_label=[names[i] for i in y_true],
                                    predicted_label=[names[i] for i in y_pred],
                                    confidence=probabilities.max(1), correct=y_true == y_pred))
    for index, name in enumerate(names):
        predictions[f"p_{name}"] = probabilities[:, index]
    plot_misclassified(predictions, out_dir / "misclassified.png")
    # Store paths relative to data/ so the file is portable and does not expose local folder names.
    predictions.insert(0, "image", test_frame.processed_path)
    predictions.drop(columns="path").to_csv(out_dir / "predictions.csv", index=False)

    training = json.loads((out_dir / "training_summary.json").read_text())
    plot_history(pd.read_csv(out_dir / "history.csv"), f"{experiment.key}: {experiment.title}",
                 out_dir / "training_curves.png", training["best_epoch"])

    print(f"{experiment.key}: test acc {metrics['accuracy']:.4f} | macro F1 {metrics['macro_f1']:.4f} | "
          f"CPU latency {metrics['latency_ms_cpu']:.1f} ms")
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", required=True, choices=sorted(EXPERIMENTS))
    run(EXPERIMENTS[parser.parse_args().experiment])
