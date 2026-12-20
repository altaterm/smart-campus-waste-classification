"""Model definitions: a custom CNN baseline and a MobileNetV2 transfer-learning model."""
import torch
from torch import nn
from torchvision.models import MobileNet_V2_Weights, mobilenet_v2


def conv_block(in_channels: int, out_channels: int) -> nn.Sequential:
    """Two 3x3 conv layers with batch norm, then 2x2 max pooling (halves the spatial size)."""
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class CustomCNN(nn.Module):
    """Baseline trained from scratch: 4 conv blocks (32-64-128-256 filters), global average pooling, dropout."""

    def __init__(self, num_classes: int = 6, dropout: float = 0.5):
        super().__init__()
        self.features = nn.Sequential(
            conv_block(3, 32),     # 224 -> 112
            conv_block(32, 64),    # 112 -> 56
            conv_block(64, 128),   # 56 -> 28
            conv_block(128, 256),  # 28 -> 14
        )
        # Global average pooling instead of flattening keeps the head small (256 x 6 weights),
        # which matters with only ~2.5k training images.
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(nn.Flatten(), nn.Dropout(dropout), nn.Linear(256, num_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.pool(self.features(x)))


def build_mobilenet_v2(num_classes: int = 6, dropout: float = 0.2, pretrained: bool = True) -> nn.Module:
    """MobileNetV2 with ImageNet weights and a new 6-class head (the original head predicts 1000 classes)."""
    weights = MobileNet_V2_Weights.IMAGENET1K_V2 if pretrained else None
    model = mobilenet_v2(weights=weights)
    model.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(model.last_channel, num_classes))
    return model


def freeze_backbone(model: nn.Module, trainable_from_block: int | None) -> None:
    """Freeze MobileNetV2 feature blocks before index `trainable_from_block` (None = freeze all 19 blocks).

    The classifier head is always trainable.
    """
    first_trainable = len(model.features) if trainable_from_block is None else trainable_from_block
    for index, block in enumerate(model.features):
        for parameter in block.parameters():
            parameter.requires_grad = index >= first_trainable
    for parameter in model.classifier.parameters():
        parameter.requires_grad = True


def keep_frozen_batchnorm_in_eval(model: nn.Module) -> None:
    """Call after model.train(): frozen BatchNorm layers must keep their ImageNet running statistics.

    Otherwise small, domain-specific batches would overwrite statistics that the frozen weights depend on.
    """
    for module in model.modules():
        if isinstance(module, nn.BatchNorm2d) and not any(p.requires_grad for p in module.parameters()):
            module.eval()


def count_parameters(model: nn.Module) -> tuple[int, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable
