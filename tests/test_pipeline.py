"""Fast checks that the data and models are wired correctly (no training). Run: python -m pytest -q"""
import torch

from src.data import build_transform, class_names, load_split, make_loader
from src.experiments import EXPERIMENTS, build_model
from src.models import count_parameters


def test_splits_are_disjoint_and_complete():
    train, val, test = (set(load_split(s).filepath) for s in ("train", "val", "test"))
    assert len(train) + len(val) + len(test) == 2527
    assert not (train & val) and not (train & test) and not (val & test)


def test_augmented_set_only_derives_from_training_images():
    augmented = load_split("train_augmented")
    assert set(augmented.source) <= set(load_split("train").filepath)


def test_loader_yields_normalised_224_batches():
    images, labels = next(iter(make_loader("val", "unit", batch_size=4, shuffle=False)))
    assert images.shape == (4, 3, 224, 224)
    assert 0.0 <= images.min() and images.max() <= 1.0
    assert labels.dtype == torch.int64


def test_imagenet_normalisation_centres_pixels():
    transform = build_transform("imagenet")
    from PIL import Image
    tensor = transform(Image.new("RGB", (224, 224), (124, 116, 104)))  # ~ImageNet mean colour
    assert tensor.abs().max() < 0.05


def test_every_experiment_outputs_one_logit_per_class():
    for experiment in EXPERIMENTS.values():
        model = build_model(experiment, len(class_names()), pretrained=False).eval()
        with torch.no_grad():
            assert model(torch.zeros(2, 3, 224, 224)).shape == (2, 6)


def test_frozen_and_fine_tuned_mobilenet_differ_in_trainable_parameters():
    _, frozen = count_parameters(build_model(EXPERIMENTS["E3"], 6, pretrained=False))
    _, fine_tuned = count_parameters(build_model(EXPERIMENTS["E4"], 6, pretrained=False))
    assert frozen == 1280 * 6 + 6  # only the new classifier head
    assert fine_tuned > frozen
