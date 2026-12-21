"""Checks for the prototype app. Run: python -m pytest -q tests/test_prototype.py"""
from pathlib import Path

import pytest
from PIL import Image

from prototype import views
from prototype.bins import BINS
from prototype.classifier import FINAL_EXPERIMENT, Prediction, WasteClassifier, prepare_photo
from src.data import class_names
from src.engine import checkpoint_path

EXAMPLES = Path(__file__).resolve().parent.parent / "prototype" / "examples"


def fake_prediction(label: str, confidence: float) -> Prediction:
    others = [name for name in BINS if name != label]
    scores = {label: confidence} | {name: (1 - confidence) / len(others) for name in others}
    return Prediction(label, confidence, scores, Image.new("RGB", (8, 8)))


def test_every_class_has_a_bin():
    assert set(BINS) == set(class_names())


@pytest.mark.parametrize("mode", ["RGB", "RGBA", "L", "P"])
def test_photos_of_any_mode_and_shape_become_model_input(mode):
    assert prepare_photo(Image.new(mode, (300, 900))).shape == (224, 224, 3)


def test_transparent_background_becomes_white():
    assert prepare_photo(Image.new("RGBA", (300, 300), (0, 0, 0, 0))).min() >= 250


def test_confident_result_names_the_bin():
    assert "Brown bin" in views.verdict(fake_prediction("glass", 0.95))


def test_uncertain_result_does_not_pick_a_bin():
    html = views.verdict(fake_prediction("glass", views.SURE_THRESHOLD - 0.01))
    assert "Not sure" in html and "bin-brown" not in html


@pytest.mark.skipif(not checkpoint_path(FINAL_EXPERIMENT.key).exists(), reason="trained model not available")
def test_trained_model_recognises_the_sample_photos():
    classifier = WasteClassifier()
    for sample in EXAMPLES.glob("*.jpg"):
        with Image.open(sample) as photo:
            prediction = classifier.classify(photo)
        assert sum(prediction.probabilities.values()) == pytest.approx(1, abs=1e-4)
        if sample.stem == "glass322":  # deliberately hard sample: the app should admit it is unsure
            assert prediction.confidence < views.SURE_THRESHOLD
        else:
            assert sample.stem.startswith(prediction.label)
