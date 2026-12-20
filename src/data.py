"""Loads Member 2's prepared TrashNet splits (224x224 JPEGs listed in data/splits/*.csv)."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

# torchvision's pretrained MobileNetV2 was trained on inputs normalised with these ImageNet statistics,
# so the fine-tuned model must see the same scaling (not the Keras-style [-1, 1]).
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def class_names() -> list[str]:
    mapping = json.loads((DATA_DIR / "splits/class_names.json").read_text())
    return [name for name, _ in sorted(mapping.items(), key=lambda kv: kv[1])]


def load_split(split: str) -> pd.DataFrame:
    """split: 'train', 'train_augmented', 'val' or 'test'. Adds an absolute 'path' column."""
    df = pd.read_csv(DATA_DIR / f"splits/{split}.csv")
    path_column = "filepath" if split == "train_augmented" else "processed_path"
    df["path"] = df[path_column].map(lambda p: str(DATA_DIR / p))
    return df


def build_transform(normalisation: str) -> T.Compose:
    """'unit' scales pixels to [0, 1] (custom CNN); 'imagenet' applies ImageNet mean/std (MobileNetV2)."""
    steps = [T.ToTensor()]
    if normalisation == "imagenet":
        steps.append(T.Normalize(IMAGENET_MEAN, IMAGENET_STD))
    elif normalisation != "unit":
        raise ValueError(f"unknown normalisation: {normalisation}")
    return T.Compose(steps)


class WasteDataset(Dataset):
    """Decodes every image once and keeps it in memory as uint8 (~150 KB each, ~0.5 GB for all splits).

    Re-decoding the same JPEGs every epoch was a large share of the training time.
    """

    def __init__(self, frame: pd.DataFrame, transform: T.Compose):
        self.paths = frame["path"].tolist()
        self.labels = frame["label_id"].astype(int).tolist()
        self.images = [np.array(Image.open(path).convert("RGB")) for path in self.paths]
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        return self.transform(self.images[index]), self.labels[index]


def make_loader(split: str, normalisation: str, batch_size: int, shuffle: bool, seed: int = 42) -> DataLoader:
    dataset = WasteDataset(load_split(split), build_transform(normalisation))
    generator = torch.Generator().manual_seed(seed)
    # num_workers=0: the dataset is small, and worker processes on Windows add startup cost and seeding issues.
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=0, generator=generator)
