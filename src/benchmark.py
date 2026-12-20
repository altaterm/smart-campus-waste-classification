"""Re-measure single-image inference latency for all trained experiments under the same conditions.

Latencies measured inside evaluate.py ran minutes apart while other work was using the machine, so the same
network could time differently. Here the models are timed back to back, in several interleaved rounds,
and the median of the rounds is written into each results/<E>/metrics.json (then rerun src.compare).

Usage:  python -m src.benchmark
"""
import json

import numpy as np
import pandas as pd
import torch
from PIL import Image

from .data import build_transform, load_split
from .engine import RESULTS_DIR, get_device, set_seed
from .evaluate import load_trained, measure_latency_ms
from .experiments import EXPERIMENTS

ROUNDS = 5


def label(device: torch.device) -> str:
    return "gpu" if device.type == "cuda" else "cpu"


def main() -> None:
    set_seed(42)
    # A fixed thread count keeps CPU timings comparable between runs and machines with the same core count.
    torch.set_num_threads(4)
    image = Image.open(load_split("test").path[0]).convert("RGB")
    keys = [k for k in EXPERIMENTS if (RESULTS_DIR / k / "metrics.json").exists()]
    models = {k: load_trained(EXPERIMENTS[k], torch.device("cpu")) for k in keys}
    inputs = {k: build_transform(EXPERIMENTS[k].normalisation)(image) for k in keys}
    devices = [torch.device("cpu")] + ([get_device()] if torch.cuda.is_available() else [])

    timings = {(k, d.type): [] for k in keys for d in devices}
    for _ in range(ROUNDS):
        for device in devices:
            for key in keys:
                timings[(key, device.type)].append(measure_latency_ms(models[key], inputs[key], device, runs=100))
            for model in models.values():
                model.to("cpu")

    rows = []
    for key in keys:
        path = RESULTS_DIR / key / "metrics.json"
        metrics = json.loads(path.read_text())
        for device in devices:
            metrics[f"latency_ms_{label(device)}"] = float(np.median(timings[(key, device.type)]))
        metrics["latency_note"] = f"median of {ROUNDS} interleaved rounds x 100 runs, batch 1, src.benchmark"
        path.write_text(json.dumps(metrics, indent=2))
        rows.append(dict(experiment=key, **{f"latency_ms_{label(d)}": metrics[f"latency_ms_{label(d)}"] for d in devices}))
    table = pd.DataFrame(rows)
    table.to_csv(RESULTS_DIR / "latency.csv", index=False)
    print(table.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
