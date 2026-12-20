"""The four compared configurations. Everything not listed here (splits, seed, input size,
loss, optimiser type, early-stopping rule) is held constant so differences come from the listed change."""
from dataclasses import dataclass

from torch import nn

from .models import CustomCNN, build_mobilenet_v2, freeze_backbone


@dataclass(frozen=True)
class Experiment:
    key: str
    title: str
    architecture: str               # "custom_cnn" or "mobilenet_v2"
    train_split: str                # "train" (original 1,765) or "train_augmented" (balanced 2,484)
    normalisation: str              # "unit" or "imagenet"
    learning_rate: float
    max_epochs: int
    patience: int                   # early stopping on validation loss
    trainable_from_block: int | None = None   # MobileNetV2 only; None = whole backbone frozen
    init_from: str | None = None    # start from another experiment's best checkpoint
    batch_size: int = 32
    weight_decay: float = 1e-4


EXPERIMENTS = {
    "E1": Experiment("E1", "Custom CNN (baseline, original training set)", "custom_cnn", "train", "unit",
                     learning_rate=1e-3, max_epochs=60, patience=10),
    "E2": Experiment("E2", "Custom CNN + augmented balanced training set", "custom_cnn", "train_augmented", "unit",
                     learning_rate=1e-3, max_epochs=60, patience=10),
    "E3": Experiment("E3", "MobileNetV2 feature extraction (frozen backbone)", "mobilenet_v2", "train_augmented",
                     "imagenet", learning_rate=1e-3, max_epochs=30, patience=7),
    # Stage 2 of transfer learning: continue from E3's trained head, unfreeze the last blocks
    # (features[14:] = the 160/320-channel inverted residual blocks + final 1x1 conv) with a 10x lower LR,
    # so the pretrained features adapt to waste images without being destroyed by large updates.
    "E4": Experiment("E4", "MobileNetV2 fine-tuned (last blocks unfrozen)", "mobilenet_v2", "train_augmented",
                     "imagenet", learning_rate=1e-4, max_epochs=30, patience=7, trainable_from_block=14,
                     init_from="E3"),
}


def build_model(experiment: Experiment, num_classes: int, pretrained: bool = True) -> nn.Module:
    if experiment.architecture == "custom_cnn":
        return CustomCNN(num_classes)
    model = build_mobilenet_v2(num_classes, pretrained=pretrained)
    freeze_backbone(model, experiment.trainable_from_block)
    return model
