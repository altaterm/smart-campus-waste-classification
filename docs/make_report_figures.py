"""Draw the two methodology figures used in report Sections 6 and 7.

Usage:  python docs/make_report_figures.py   -> docs/figures/fig_pipeline.png, docs/figures/fig_transfer_stages.png
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

OUT = Path(__file__).resolve().parent / "figures"
INK = "#1f2933"
MUTED = "#52606d"
FILL = {"data": "#e4ecf7", "train": "#fdf0d5", "model": "#dff3e4", "out": "#f3e1f0"}
EDGE = {"data": "#3e6aa8", "train": "#c98a12", "model": "#2f8f4e", "out": "#9b4a8c"}


def box(ax, x, y, w, h, title, detail, kind):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                facecolor=FILL[kind], edgecolor=EDGE[kind], linewidth=1.4))
    ax.text(x + w / 2, y + h * 0.68, title, ha="center", va="center", fontsize=11, fontweight="bold", color=INK)
    ax.text(x + w / 2, y + h * 0.32, detail, ha="center", va="center", fontsize=9.5, color=MUTED, linespacing=1.3)


def arrow(ax, start, end, dashed=False):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=12, color=INK, linewidth=1.2,
                                 linestyle="--" if dashed else "-"))


def pipeline_figure():
    fig, ax = plt.subplots(figsize=(9, 4.4))
    ax.set_xlim(-0.1, 9.1)
    ax.set_ylim(0.3, 4.3)
    ax.axis("off")
    w, h, y = 1.58, 1.3, 2.5
    xs = [0.02 + i * 1.85 for i in range(5)]
    box(ax, xs[0], y, w, h, "Input image", "photo of one item\n512 x 384\n(TrashNet)", "data")
    box(ax, xs[1], y, w, h, "Resize", "224 x 224 RGB\narea interpolation\n(Section 5.1)", "data")
    box(ax, xs[2], y, w, h, "Normalise", "CNN: pixels / 255\nMobileNetV2:\nImageNet mean/std", "data")
    box(ax, xs[3], y, w, h, "CNN model", "E1/E2: custom CNN\nE3/E4: MobileNetV2\n(Section 7)", "model")
    box(ax, xs[4], y, w, h, "Prediction", "softmax over\n6 waste classes\n+ confidence", "out")
    for a, b in zip(xs[:-1], xs[1:]):
        arrow(ax, (a + w, y + h / 2), (b, y + h / 2))

    box(ax, xs[1], 0.45, w + 1.85, 1.2, "Training only: augmentation",
        "flips, rotation, zoom, lighting, blur\n1,765 -> 2,484 images (E2-E4)", "train")
    arrow(ax, (xs[1] + w / 2, y), (xs[1] + w / 2, 1.65), dashed=True)
    arrow(ax, (xs[2] + w / 2, 1.65), (xs[2] + w / 2, y), dashed=True)
    box(ax, xs[3], 0.45, w + 1.85, 1.2, "Evaluation (test set, once)",
        "accuracy, precision, recall, F1,\nconfusion matrix, latency (Sec. 8)", "out")
    arrow(ax, (xs[4] + w / 2, y), (xs[4] + w / 2, 1.65))
    ax.text(4.5, 4.15, "Input image to predicted waste class", ha="center", fontsize=13, fontweight="bold", color=INK)
    fig.tight_layout()
    fig.savefig(OUT / "fig_pipeline.png", dpi=200)
    plt.close(fig)


def transfer_stages_figure():
    """MobileNetV2 has 19 feature blocks (index 0-18); show which are trained in E3 and E4."""
    fig, ax = plt.subplots(figsize=(8, 3.2))
    ax.set_xlim(-4.3, 21.2)
    ax.set_ylim(-1.5, 2.7)
    ax.axis("off")
    rows = [("E3: stage 1\nfrozen backbone\nLR 1e-3", None, 1.4), ("E4: stage 2\nfine-tuning\nLR 1e-4", 14, 0.1)]
    for label, first_trainable, y in rows:
        ax.text(-4.2, y + 0.4, label, va="center", fontsize=10, color=INK)
        for block in range(19):
            trainable = first_trainable is not None and block >= first_trainable
            ax.add_patch(FancyBboxPatch((block, y), 0.86, 0.8, boxstyle="round,pad=0.01,rounding_size=0.08",
                                        facecolor=FILL["train"] if trainable else "#e5e8eb",
                                        edgecolor=EDGE["train"] if trainable else "#9aa5b1", linewidth=1))
            ax.text(block + 0.43, y + 0.4, str(block), ha="center", va="center", fontsize=8.5, color=INK)
        ax.add_patch(FancyBboxPatch((19.2, y), 1.9, 0.8, boxstyle="round,pad=0.01,rounding_size=0.08",
                                    facecolor=FILL["model"], edgecolor=EDGE["model"], linewidth=1.2))
        ax.text(20.15, y + 0.4, "head\n1280->6", ha="center", va="center", fontsize=8, color=INK)
    ax.text(9.5, 2.5, "MobileNetV2 feature blocks 0-18 (ImageNet pre-trained)", ha="center", fontsize=11.5,
            fontweight="bold", color=INK)
    ax.text(16.0, -0.45, "blocks 14-18 unfrozen in E4\n(160/320-channel blocks + final 1x1 conv)", ha="center",
            fontsize=9, color=EDGE["train"])
    legend = [(0, "#e5e8eb", "#9aa5b1", "frozen (ImageNet weights)"), (7.4, FILL["train"], EDGE["train"], "trained"),
              (11.0, FILL["model"], EDGE["model"], "new head (trained in both stages)")]
    for x, face, edge, text in legend:
        ax.add_patch(FancyBboxPatch((x, -1.35), 0.6, 0.35, boxstyle="square,pad=0", facecolor=face, edgecolor=edge))
        ax.text(x + 0.8, -1.17, text, va="center", fontsize=9, color=MUTED)
    fig.tight_layout()
    fig.savefig(OUT / "fig_transfer_stages.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    pipeline_figure()
    transfer_stages_figure()
    print("written:", *sorted(p.name for p in OUT.glob("*.png")))
