"""Shared training/inference helpers."""
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # Deterministic cuDNN kernels so a rerun reproduces the reported numbers (at a small speed cost).
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def checkpoint_path(experiment_key: str) -> Path:
    return MODELS_DIR / f"{experiment_key}_best.pt"


@torch.no_grad()
def predict(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[np.ndarray, np.ndarray, float]:
    """Returns (true labels, softmax probabilities, mean cross-entropy loss)."""
    model.eval()
    loss_fn = nn.CrossEntropyLoss(reduction="sum")
    labels, probabilities, total_loss = [], [], 0.0
    for images, targets in loader:
        images, targets = images.to(device), targets.to(device)
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            logits = model(images)
        total_loss += loss_fn(logits.float(), targets).item()
        probabilities.append(torch.softmax(logits.float(), dim=1).cpu().numpy())
        labels.append(targets.cpu().numpy())
    y_true = np.concatenate(labels)
    return y_true, np.concatenate(probabilities), total_loss / len(y_true)
