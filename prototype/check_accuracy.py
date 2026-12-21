"""Confirms the app gives the same accuracy as the report, feeding it the ORIGINAL 512x384 photos as a user would.

Also shows how accuracy changes with the "not sure" threshold. Choose the threshold on the validation table only.
Usage:  python -m prototype.check_accuracy --split test   (or val; about 30 seconds each)
"""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import torch
from PIL import Image

from src.data import DATA_DIR, load_split
from src.engine import RESULTS_DIR

from .classifier import FINAL_EXPERIMENT, WasteClassifier


def classify_split(classifier: WasteClassifier, split: str) -> pd.DataFrame:
    frame = load_split(split)

    def classify_row(filepath: str) -> tuple[str, float]:
        with Image.open(DATA_DIR / "raw" / filepath) as photo:
            prediction = classifier.classify(photo)
        return prediction.label, prediction.confidence

    with ThreadPoolExecutor(max_workers=3) as pool:
        frame[["predicted", "confidence"]] = list(pool.map(classify_row, frame.filepath))
    frame["correct"] = frame.predicted == frame.label
    return frame


def threshold_table(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for threshold in (0.0, 0.5, 0.6, 0.7, 0.8, 0.9):
        sure = frame[frame.confidence >= threshold]
        rows.append(dict(threshold=threshold, answered=len(sure) / len(frame), accuracy_when_sure=sure.correct.mean(),
                         mistakes_flagged=1 - (~sure.correct).sum() / (~frame.correct).sum()))
    return pd.DataFrame(rows).round(3)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["val", "test"], default="test")
    split_name = parser.parse_args().split
    torch.set_num_threads(1)  # parallelism comes from the thread pool
    results = classify_split(WasteClassifier(), split_name)
    reported = json.loads((RESULTS_DIR / FINAL_EXPERIMENT.key / "metrics.json").read_text())
    expected = reported["accuracy" if split_name == "test" else "val_accuracy"]
    print(f"{split_name}: app accuracy {results.correct.mean():.4f}, reported {expected:.4f} ({len(results)} photos)")
    print(threshold_table(results).to_string(index=False))
