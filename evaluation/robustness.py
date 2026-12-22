"""Member 4: robustness of E1-E4 to campus-like image conditions (Objective 5 / Section 2.2 of the report).

TrashNet photos were taken in good light on a plain white background. A student's phone photo on campus may be
darker, brighter, blurred, noisy, compressed, or have a colour cast from indoor lighting. Each condition below
is applied to the 381 held-out test images (already resized to 224x224 by Member 2's pipeline) and every
trained model is re-evaluated. No model is retrained; the test set is still never used for any training decision.

Two test-time corrections are also evaluated, reusing the image processing techniques from Section 5.4 / CV theory:
  * CLAHE on the L channel of LAB for dark images
  * Gray-world white balance for the colour-cast image

Outputs (evaluation/outputs/): robustness.csv, robustness_per_class_E4.csv, fig_robustness.png,
fig_corruption_examples.png
Usage:  python -m evaluation.robustness
"""
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import f1_score

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.data import build_transform, class_names, load_split  # noqa: E402
from src.engine import set_seed  # noqa: E402
from src.evaluate import load_trained  # noqa: E402
from src.experiments import EXPERIMENTS  # noqa: E402

OUT = Path(__file__).resolve().parent / "outputs"
OUT.mkdir(parents=True, exist_ok=True)
rng_seed = 42


# ---------------------------------------------------------------- conditions (all operate on uint8 RGB 224x224)
def scale_brightness(f):
    return lambda img, rng: np.clip(img.astype(np.float32) * f, 0, 255).astype(np.uint8)


def gamma(g):  # g > 1 darkens mid-tones like an under-exposed photo
    lut = np.array([((i / 255.0) ** g) * 255 for i in range(256)], np.uint8)
    return lambda img, rng: cv2.LUT(img, lut)


def low_contrast(f):
    return lambda img, rng: np.clip((img.astype(np.float32) - 128) * f + 128, 0, 255).astype(np.uint8)


def blur(sigma):
    return lambda img, rng: cv2.GaussianBlur(img, (0, 0), sigma)


def noise(sigma):
    return lambda img, rng: np.clip(img.astype(np.float32) + rng.normal(0, sigma, img.shape), 0, 255).astype(np.uint8)


def jpeg(quality):
    def apply(img, rng):
        _, buf = cv2.imencode(".jpg", cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, quality])
        return cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    return apply


def warm_cast(img, rng):  # tungsten / warm LED light: more red, less blue
    gains = np.array([1.20, 1.0, 0.75], np.float32)
    return np.clip(img.astype(np.float32) * gains, 0, 255).astype(np.uint8)


def clahe(img):
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
    lab[..., 0] = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


def gray_world(img):
    x = img.astype(np.float32)
    means = x.reshape(-1, 3).mean(0)
    return np.clip(x * (means.mean() / means), 0, 255).astype(np.uint8)


def then(first, fix):
    return lambda img, rng: fix(first(img, rng))


CONDITIONS = [  # (group, name, function)
    ("Clean", "Clean (original test images)", lambda img, rng: img),
    ("Lighting", "Darker: brightness x0.6", scale_brightness(0.6)),
    ("Lighting", "Much darker: brightness x0.35", scale_brightness(0.35)),
    ("Lighting", "Under-exposed: gamma 2.0", gamma(2.0)),
    ("Lighting", "Over-exposed: brightness x1.4", scale_brightness(1.4)),
    ("Lighting", "Low contrast x0.5", low_contrast(0.5)),
    ("Lighting", "Warm indoor colour cast", warm_cast),
    ("Camera", "Gaussian blur sigma 2", blur(2.0)),
    ("Camera", "Gaussian noise sigma 20", noise(20.0)),
    ("Camera", "JPEG quality 15", jpeg(15)),
    ("Correction", "Much darker + CLAHE", then(scale_brightness(0.35), clahe)),
    ("Correction", "Under-exposed + CLAHE", then(gamma(2.0), clahe)),
    ("Correction", "Warm cast + gray-world white balance", then(warm_cast, gray_world)),
    ("Correction", "Clean + CLAHE (side effect check)", lambda img, rng: clahe(img)),
]


@torch.no_grad()
def evaluate(model, transform, images, labels):
    probs = []
    for start in range(0, len(images), 64):
        batch = torch.stack([transform(im) for im in images[start:start + 64]])
        probs.append(torch.softmax(model(batch), 1).numpy())
    p = np.concatenate(probs)
    yhat = p.argmax(1)
    return (yhat == labels).mean(), f1_score(labels, yhat, average="macro", labels=range(6), zero_division=0), yhat, p


def main():
    set_seed(42)
    torch.set_num_threads(max(1, torch.get_num_threads()))
    names = class_names()
    test = load_split("test")
    clean = [np.array(Image.open(p).convert("RGB")) for p in test.path]
    labels = test.label_id.to_numpy()

    models = {key: load_trained(EXPERIMENTS[key], torch.device("cpu")) for key in ["E1", "E2", "E3", "E4"]}
    transforms = {key: build_transform(EXPERIMENTS[key].normalisation) for key in models}

    rows, per_class = [], []
    examples = {}
    for group, cname, fn in CONDITIONS:
        rng = np.random.default_rng(rng_seed)  # same noise for every model
        images = [fn(im, rng) for im in clean]
        examples[cname] = images[0:1] + [images[i] for i in (60, 140, 200, 300)]
        for key, model in models.items():
            acc, f1, yhat, p = evaluate(model, transforms[key], images, labels)
            rows.append(dict(group=group, condition=cname, experiment=key, accuracy=acc, macro_f1=f1,
                             mean_confidence=p.max(1).mean(),
                             answered_at_0_8=(p.max(1) >= 0.8).mean(),
                             acc_when_sure=((yhat == labels)[p.max(1) >= 0.8]).mean() if (p.max(1) >= 0.8).any() else np.nan))
            if key == "E4":
                f1s = f1_score(labels, yhat, average=None, labels=range(6), zero_division=0)
                per_class.append(dict(condition=cname, **{n: f for n, f in zip(names, f1s)},
                                      most_predicted=names[np.bincount(yhat, minlength=6).argmax()],
                                      share_most_predicted=np.bincount(yhat, minlength=6).max() / len(yhat)))
        print(f"{cname:45s} " + "  ".join(f"{r['experiment']} {r['accuracy']:.3f}/{r['macro_f1']:.3f}"
                                          for r in rows[-4:]), flush=True)

    df = pd.DataFrame(rows)
    clean_acc = df[df.group == "Clean"].set_index("experiment").accuracy
    df["acc_drop_pts"] = 100 * (df.experiment.map(clean_acc) - df.accuracy)
    df.to_csv(OUT / "robustness.csv", index=False)
    pd.DataFrame(per_class).to_csv(OUT / "robustness_per_class_E4.csv", index=False)

    # ------------------------------------------------------------ figure: accuracy per condition and model
    shown = [c for g, c, _ in CONDITIONS if g in ("Clean", "Lighting", "Camera")]
    pivot = df.pivot(index="condition", columns="experiment", values="accuracy").loc[shown]
    fig, ax = plt.subplots(figsize=(11, 4.2))
    x = np.arange(len(shown)); w = 0.2
    colours = dict(E1="#4C72B0", E2="#DD8452", E3="#55A868", E4="#C44E52")
    for i, key in enumerate(["E1", "E2", "E3", "E4"]):
        ax.bar(x + (i - 1.5) * w, pivot[key], w, label=key, color=colours[key])
    ax.set_xticks(x, [s.replace(": ", ":\n").replace(" (original test images)", "") for s in shown],
                  fontsize=7.5, rotation=0)
    ax.set_ylabel("Test accuracy"); ax.set_ylim(0, 1); ax.grid(axis="y", alpha=0.3); ax.legend(ncol=4, fontsize=8)
    ax.set_title("Accuracy of each model on the 381 test images under simulated campus photo conditions", fontsize=10)
    fig.tight_layout(); fig.savefig(OUT / "fig_robustness.png", dpi=150); plt.close(fig)

    # ------------------------------------------------------------ figure: what the conditions look like
    shown_ex = ["Clean (original test images)", "Much darker: brightness x0.35", "Much darker + CLAHE",
                "Under-exposed: gamma 2.0", "Over-exposed: brightness x1.4", "Warm indoor colour cast",
                "Warm cast + gray-world white balance", "Gaussian blur sigma 2", "Gaussian noise sigma 20",
                "JPEG quality 15"]
    fig, axes = plt.subplots(2, 5, figsize=(12, 5.4))
    for ax, cname in zip(axes.ravel(), shown_ex):
        ax.imshow(examples[cname][2]); ax.axis("off")
        ax.set_title(cname.replace(": ", "\n").replace(" (original test images)", "").replace(" + ", "\n+ "), fontsize=8)
    fig.tight_layout(); fig.savefig(OUT / "fig_corruption_examples.png", dpi=130); plt.close(fig)

    pd.set_option("display.width", 220)
    print(df.pivot(index="condition", columns="experiment", values="accuracy").loc[[c for _, c, _ in CONDITIONS]].round(3))
    print(df.pivot(index="condition", columns="experiment", values="macro_f1").loc[[c for _, c, _ in CONDITIONS]].round(3))
    print(pd.DataFrame(per_class).round(3).to_string(index=False))
    print(df[df.experiment == "E4"][["condition", "mean_confidence", "answered_at_0_8", "acc_when_sure"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
