"""HTML fragments shown by the app. All text comes from fixed class names and result files, never from user input."""
import json

import pandas as pd

from src.engine import RESULTS_DIR

from .bins import BINS, DISPLAY_NAMES
from .classifier import FINAL_EXPERIMENT, Prediction

# Chosen on the validation set (python -m prototype.check_accuracy --split val): the model answers
# 90% of photos at this level and is right on 96.5% of those.
SURE_THRESHOLD = 0.80

HEADER = """
<header class="intro">
  <h1>Which bin does it go in?</h1>
  <p>Take a photo of one item made of cardboard, glass, metal, paper or plastic. A model trained on 1,765 waste photos names the material
     and points you to the right campus recycling bin.</p>
</header>"""

EMPTY_VERDICT = """
<section class="bin bin-empty">
  <div class="slot"></div>
  <h2>Add a photo to start</h2>
  <p>Upload one, use your camera, or pick a sample below the photo box.</p>
</section>"""


def percent(value: float) -> str:
    if value > 0.99:
        return "over 99%"
    return "under 1%" if value < 0.01 else f"{value:.0%}"


def verdict(prediction: Prediction) -> str:
    if prediction.confidence < SURE_THRESHOLD:
        return unsure_verdict(prediction)
    target = BINS[prediction.label]
    return f"""
<section class="bin bin-{target.key}">
  <div class="slot"></div>
  <h2>{target.name}</h2>
  <p class="material">{DISPLAY_NAMES[prediction.label]}, {percent(prediction.confidence)} confident</p>
  <p>{target.tip}</p>
</section>"""


def unsure_verdict(prediction: Prediction) -> str:
    first, second = sorted(prediction.probabilities, key=prediction.probabilities.get, reverse=True)[:2]
    options = "".join(f"<li><b>{DISPLAY_NAMES[n]}</b> ({percent(prediction.probabilities[n])}): "
                      f"{BINS[n].name.lower()}</li>" for n in (first, second))
    return f"""
<section class="bin bin-unsure">
  <div class="slot"></div>
  <h2>Not sure about this one</h2>
  <p>This app only knows cardboard, glass, metal, paper, plastic and general waste. Electronics, batteries and
     bulbs need an e-waste collection point, not these bins.</p>
  <p class="closest">If it is one of those materials, the closest matches are:</p>
  <ul>{options}</ul>
  <p>A photo of the whole item on a plain background, in good light, may settle it.</p>
</section>"""


def confidence_bars(prediction: Prediction) -> str:
    rows = []
    for name, score in sorted(prediction.probabilities.items(), key=lambda item: item[1], reverse=True):
        colour = f"fill-{BINS[name].key}" if name == prediction.label else "fill-rest"
        rows.append(f'<div class="bar-row"><span>{DISPLAY_NAMES[name]}</span>'
                    f'<div class="track"><div class="{colour}" style="width:{score:.1%}"></div></div>'
                    f"<span>{percent(score)}</span></div>")
    return f'<section class="bars"><h3>How the materials compared</h3>{"".join(rows)}</section>'


def model_summary() -> str:
    metrics = json.loads((RESULTS_DIR / FINAL_EXPERIMENT.key / "metrics.json").read_text())
    return f"""
<section class="about">
  <h2>Right on {metrics['accuracy']:.1%} of {metrics['test_images']} photos it had never seen</h2>
  <p>The app runs MobileNetV2, a compact network pre-trained on ImageNet and fine-tuned on the TrashNet waste
     dataset. It scored highest of the four versions we trained and compared. When it is less than
     {SURE_THRESHOLD:.0%} confident, the app says so instead of guessing.</p>
</section>"""


def comparison_table() -> str:
    summary = pd.read_csv(RESULTS_DIR / "summary.csv")
    names = {"E1": "Custom CNN", "E2": "Custom CNN, augmented images", "E3": "MobileNetV2, new final layer only",
             "E4": "MobileNetV2, fine-tuned (used here)"}
    rows = "".join(f'<tr class="{"chosen" if r.experiment == FINAL_EXPERIMENT.key else ""}">'
                   f"<th scope='row'>{names[r.experiment]}</th><td>{r.accuracy:.1%}</td><td>{r.macro_f1:.3f}</td>"
                   f"<td>{r.latency_ms_cpu:.0f} ms</td></tr>" for r in summary.itertuples())
    return f"""
<section class="about"><h3>The four versions we compared</h3>
<div class="scroll"><table><thead><tr><th scope="col">Model</th><th scope="col">Test accuracy</th>
<th scope="col">Macro F1</th><th scope="col">Model time (CPU)</th></tr></thead><tbody>{rows}</tbody></table></div>
</section>"""


def class_table() -> str:
    report = pd.read_csv(RESULTS_DIR / FINAL_EXPERIMENT.key / "classification_report.csv", index_col=0)
    rows = "".join(f"<tr><th scope='row'>{DISPLAY_NAMES[n]}</th><td>{report.loc[n, 'precision']:.0%}</td>"
                   f"<td>{report.loc[n, 'recall']:.0%}</td><td>{report.loc[n, 'support']:.0f}</td></tr>" for n in BINS)
    return f"""
<section class="about"><h3>Accuracy by material</h3>
<div class="scroll"><table><thead><tr><th scope="col">Material</th><th scope="col">Right when it names it</th>
<th scope="col">Items it finds</th><th scope="col">Test photos</th></tr></thead><tbody>{rows}</tbody></table></div>
</section>"""


HEATMAP_GUIDE = """
<section class="explain">
  <h3>Where the model looked</h3>
  <p>The yellow and orange glow marks the areas with the most influence on the answer. If it falls on the background instead of the item,
     treat the result with care and try another photo.</p>
</section>"""

CONFUSION_CAPTION = """
<section class="about"><h3>What gets mixed up</h3>
<p>Each row is the true material and each column is what the model said. Numbers off the diagonal are mistakes.</p>
</section>"""

LIMITS = """
<section class="about"><h3>What it can't do</h3>
<ul>
  <li>It only knows six materials. Show it anything else, such as a laptop, and it may say it is not sure or wrongly pick one of them.</li>
  <li>It learned from single items on plain backgrounds. We haven't measured it on real campus photos.</li>
  <li>Non-recyclable items are its weakest material: it missed 5 of the 20 in the test.</li>
  <li>Clear plastic, glass and shiny metal are the easiest to mix up.</li>
  <li>Bin colours follow the common Malaysian scheme. Check the label on the bin, as local rules vary.</li>
</ul></section>"""
