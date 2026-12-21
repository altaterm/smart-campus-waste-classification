"""Runs the trained E4 model on a user's photo and shows which image regions drove the decision."""
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageOps

from src.data import build_transform
from src.engine import checkpoint_path
from src.experiments import EXPERIMENTS, build_model

FINAL_EXPERIMENT = EXPERIMENTS["E4"]
IMAGE_SIZE = 224


@dataclass(frozen=True)
class Prediction:
    label: str
    confidence: float
    probabilities: dict[str, float]
    heatmap: Image.Image


def to_upright_rgb(photo: Image.Image) -> Image.Image:
    upright = ImageOps.exif_transpose(photo)  # phones store rotation as metadata
    if upright.has_transparency_data:
        # Cut-out images would otherwise turn black behind the item; TrashNet backgrounds are light.
        layer = upright.convert("RGBA")
        upright = Image.alpha_composite(Image.new("RGBA", layer.size, "white"), layer)
    return upright.convert("RGB")


def prepare_photo(photo: Image.Image) -> np.ndarray:
    """Same steps as preprocessing/prepare_dataset.py, so the model sees what it was trained on."""
    upright = to_upright_rgb(photo)
    resized = cv2.resize(np.asarray(upright), (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_AREA)
    # The training images were saved as quality-95 JPEGs after resizing; skipping that shifts some predictions.
    _, jpeg = cv2.imencode(".jpg", cv2.cvtColor(resized, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])
    return np.array(Image.open(BytesIO(jpeg.tobytes())).convert("RGB"))


def overlay_heatmap(photo: Image.Image, relevance: np.ndarray) -> Image.Image:
    upright = to_upright_rgb(photo)
    upright.thumbnail((720, 720))
    pixels = np.asarray(upright)
    mask = cv2.resize(relevance, upright.size, interpolation=cv2.INTER_CUBIC).clip(0, 1)
    colours = cv2.cvtColor(cv2.applyColorMap((mask * 255).astype(np.uint8), cv2.COLORMAP_INFERNO), cv2.COLOR_BGR2RGB)
    weight = (0.65 * mask)[..., None]  # irrelevant regions stay as the plain photo
    return Image.fromarray((pixels * (1 - weight) + colours * weight).astype(np.uint8))


class WasteClassifier:
    def __init__(self, checkpoint: Path = checkpoint_path(FINAL_EXPERIMENT.key)):
        if not checkpoint.exists():
            raise FileNotFoundError(f"Trained model not found at {checkpoint}. Copy E4_best.pt there or run run_all.ps1.")
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        self.class_names: list[str] = saved["class_names"]
        self.model = build_model(FINAL_EXPERIMENT, len(self.class_names), pretrained=False)
        self.model.load_state_dict(saved["state_dict"])
        self.model.eval().requires_grad_(False)
        self.transform = build_transform(saved["normalisation"])

    def classify(self, photo: Image.Image) -> Prediction:
        batch = self.transform(prepare_photo(photo)).unsqueeze(0)
        # Gradients are only needed from the last feature maps onwards (Grad-CAM), which keeps this fast on a CPU.
        feature_maps = self.model.features(batch).requires_grad_(True)
        logits = self.model.classifier(feature_maps.mean(dim=(2, 3)))
        probabilities = torch.softmax(logits.detach(), dim=1)[0]
        winner = int(probabilities.argmax())

        gradients = torch.autograd.grad(logits[0, winner], feature_maps)[0]
        channel_weights = gradients.mean(dim=(2, 3), keepdim=True)
        relevance = torch.relu((channel_weights * feature_maps).sum(dim=1))[0].detach().numpy()
        relevance = relevance / max(float(relevance.max()), 1e-8)

        scores = {name: float(p) for name, p in zip(self.class_names, probabilities)}
        return Prediction(self.class_names[winner], float(probabilities[winner]), scores,
                          overlay_heatmap(photo, relevance))
