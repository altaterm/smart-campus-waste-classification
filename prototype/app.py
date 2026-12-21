"""Campus waste-sorting app: photo in, material and recycling bin out, using the trained E4 model.

Usage:  python -m prototype.app   then open http://127.0.0.1:7860
"""
from pathlib import Path

import gradio as gr
from PIL import Image

from src.engine import RESULTS_DIR

from . import views
from .classifier import FINAL_EXPERIMENT, WasteClassifier

HERE = Path(__file__).resolve().parent
SAMPLES = [str(path) for path in sorted((HERE / "examples").glob("*.jpg"))]
ONE_HOUR = 3600

# Overpass is based on road-sign lettering, which suits labels people read while standing at a bin.
THEME = gr.themes.Base(
    font=[gr.themes.GoogleFont("Overpass", weights=(400, 700, 800)), "Segoe UI", "sans-serif"],
    text_size="lg",
    primary_hue="slate",
).set(body_background_fill="#f3f6f5", block_background_fill="#ffffff", block_border_color="#ccd5d5",
      body_text_color="#17262b")

# The bin colours are designed for a light page, so ignore the system's dark setting. The live region must sit on
# the container that stays on the page, or screen readers don't announce new results.
ON_LOAD = """() => {
  document.body.classList.remove('dark');
  document.getElementById('verdict')?.setAttribute('aria-live', 'polite');
}"""

classifier = WasteClassifier()


def sort_item(photo: Image.Image | None):
    if photo is None:
        return views.EMPTY_VERDICT, "", None, gr.update(visible=False)
    prediction = classifier.classify(photo)
    return views.verdict(prediction), views.confidence_bars(prediction), prediction.heatmap, gr.update(visible=True)


def build_app() -> gr.Blocks:
    # Uploaded photos are temporary files; delete_cache removes them within about two hours.
    with gr.Blocks(title="Campus waste sorter", analytics_enabled=False, delete_cache=(ONE_HOUR, ONE_HOUR)) as app:
        gr.HTML(views.HEADER, padding=False)
        with gr.Tab("Sort an item"):
            with gr.Row(equal_height=False):
                with gr.Column(min_width=320):
                    photo = gr.Image(type="pil", image_mode=None, sources=["upload", "webcam", "clipboard"], height=340,
                                     label="Your photo", webcam_options=gr.WebcamOptions(mirror=False))
                    gr.Examples(SAMPLES, inputs=photo, label="Sample photos from the test set", cache_examples=False)
                with gr.Column(min_width=320):
                    verdict = gr.HTML(views.EMPTY_VERDICT, padding=False, elem_id="verdict")
                    bars = gr.HTML(padding=False)
            with gr.Row(visible=False, equal_height=False) as explanation:
                heatmap = gr.Image(show_label=False, interactive=False, height=340, min_width=320,
                                   buttons=["fullscreen"], alt_text="Your photo with the most influential areas lit up")
                with gr.Column(min_width=320):
                    gr.HTML(views.HEATMAP_GUIDE, padding=False)
            photo.change(sort_item, inputs=photo, outputs=[verdict, bars, heatmap, explanation],
                         show_progress="minimal")
        with gr.Tab("How well it works"):
            for section in (views.model_summary(), views.comparison_table(), views.class_table(),
                            views.CONFUSION_CAPTION):
                gr.HTML(section, padding=False)
            gr.Image(str(RESULTS_DIR / FINAL_EXPERIMENT.key / "confusion_matrix.png"), interactive=False, height=460,
                     show_label=False, buttons=["fullscreen"], alt_text="Confusion matrix of the 381 test photos")
            gr.HTML(views.LIMITS, padding=False)
    return app


if __name__ == "__main__":
    build_app().launch(theme=THEME, css_paths=[HERE / "style.css"], js=ON_LOAD, max_file_size="15mb",
                       footer_links=[])
