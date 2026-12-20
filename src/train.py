"""Train one experiment and keep the checkpoint with the lowest validation loss.

Usage:  python -m src.train --experiment E1   [--max-epochs 2  for a quick smoke run]
"""
import argparse
import json
import time

import pandas as pd
import torch
from sklearn.metrics import f1_score
from torch import nn

from .data import class_names, make_loader
from .engine import RESULTS_DIR, checkpoint_path, get_device, predict, set_seed
from .experiments import EXPERIMENTS, Experiment, build_model
from .models import count_parameters, keep_frozen_batchnorm_in_eval

SEED = 42


def train_one_epoch(model, loader, optimiser, scaler, loss_fn, device) -> tuple[float, float]:
    model.train()
    keep_frozen_batchnorm_in_eval(model)
    total_loss, correct, seen = 0.0, 0, 0
    for images, targets in loader:
        images, targets = images.to(device), targets.to(device)
        optimiser.zero_grad(set_to_none=True)
        # Mixed precision roughly halves activation memory, needed to fit batch 32 in the 2 GB MX450.
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            logits = model(images)
            loss = loss_fn(logits, targets)
        scaler.scale(loss).backward()
        scaler.step(optimiser)
        scaler.update()
        total_loss += loss.item() * len(targets)
        correct += (logits.argmax(1) == targets).sum().item()
        seen += len(targets)
    return total_loss / seen, correct / seen


def load_initial_weights(model: nn.Module, experiment: Experiment, device: torch.device) -> None:
    if experiment.init_from is None:
        return
    source = checkpoint_path(experiment.init_from)
    if not source.exists():
        raise FileNotFoundError(f"{experiment.key} starts from {experiment.init_from}; train that first ({source})")
    model.load_state_dict(torch.load(source, map_location=device)["state_dict"])


def run(experiment: Experiment, max_epochs: int | None = None) -> None:
    set_seed(SEED)
    device = get_device()
    names = class_names()
    model = build_model(experiment, len(names)).to(device)
    load_initial_weights(model, experiment, device)
    total_params, trainable_params = count_parameters(model)
    print(f"{experiment.key}: {experiment.title} | device={device} | params={total_params:,} "
          f"(trainable {trainable_params:,})")

    train_loader = make_loader(experiment.train_split, experiment.normalisation, experiment.batch_size, shuffle=True)
    val_loader = make_loader("val", experiment.normalisation, experiment.batch_size, shuffle=False)

    optimiser = torch.optim.Adam((p for p in model.parameters() if p.requires_grad),
                                 lr=experiment.learning_rate, weight_decay=experiment.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimiser, mode="min", factor=0.5, patience=3)
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")
    loss_fn = nn.CrossEntropyLoss()

    out_dir = RESULTS_DIR / experiment.key
    out_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path(experiment.key).parent.mkdir(parents=True, exist_ok=True)

    history, best_val_loss, best_epoch, epochs_without_improvement = [], float("inf"), 0, 0
    started = time.perf_counter()
    for epoch in range(1, (max_epochs or experiment.max_epochs) + 1):
        epoch_start = time.perf_counter()
        train_loss, train_acc = train_one_epoch(model, train_loader, optimiser, scaler, loss_fn, device)
        y_true, probabilities, val_loss = predict(model, val_loader, device)
        y_pred = probabilities.argmax(1)
        val_acc = (y_pred == y_true).mean()
        val_macro_f1 = f1_score(y_true, y_pred, average="macro")
        current_lr = optimiser.param_groups[0]["lr"]
        scheduler.step(val_loss)
        history.append(dict(epoch=epoch, train_loss=train_loss, train_acc=train_acc, val_loss=val_loss,
                            val_acc=val_acc, val_macro_f1=val_macro_f1, lr=current_lr,
                            epoch_seconds=time.perf_counter() - epoch_start))
        improved = val_loss < best_val_loss
        print(f"  epoch {epoch:2d}  train_loss {train_loss:.4f} acc {train_acc:.3f} | val_loss {val_loss:.4f} "
              f"acc {val_acc:.3f} macroF1 {val_macro_f1:.3f} | lr {current_lr:.1e}{'  *' if improved else ''}")
        if improved:
            best_val_loss, best_epoch, epochs_without_improvement = val_loss, epoch, 0
            torch.save(dict(state_dict=model.state_dict(), experiment=experiment.key, class_names=names,
                            normalisation=experiment.normalisation, architecture=experiment.architecture,
                            epoch=epoch), checkpoint_path(experiment.key))
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= experiment.patience:
                print(f"  early stop: no val-loss improvement for {experiment.patience} epochs")
                break

    pd.DataFrame(history).to_csv(out_dir / "history.csv", index=False)
    summary = dict(experiment=experiment.key, title=experiment.title, device=str(device),
                   gpu=torch.cuda.get_device_name(0) if device.type == "cuda" else None,
                   epochs_run=len(history), best_epoch=best_epoch, best_val_loss=best_val_loss,
                   training_seconds=time.perf_counter() - started, total_params=total_params,
                   trainable_params=trainable_params, train_images=len(train_loader.dataset),
                   **{k: v for k, v in vars(experiment).items() if k not in ("key", "title")})
    (out_dir / "training_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"  best epoch {best_epoch} (val_loss {best_val_loss:.4f}); "
          f"{summary['training_seconds'] / 60:.1f} min total")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", required=True, choices=sorted(EXPERIMENTS))
    parser.add_argument("--max-epochs", type=int, default=None, help="override, for quick smoke tests")
    args = parser.parse_args()
    run(EXPERIMENTS[args.experiment], args.max_epochs)
