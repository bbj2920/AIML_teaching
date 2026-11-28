"""Static teaching diagrams, rendered to PNG bytes at build time."""
from __future__ import annotations

import io

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Ellipse, FancyArrowPatch, FancyBboxPatch

BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
INK, MUTED, PALE, SURFACE = "#0b0b0b", "#52514e", "#e9e8e4", "#fcfcfb"

WORKFLOW = ["Ask a\nquestion", "Get\ndata", "Clean", "Explore\n(EDA)", "Model", "Evaluate", "Communicate"]


def _png(fig) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, facecolor=SURFACE, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    return buf.getvalue()


def _box(ax, x, y, w, h, text, fill, color, size=15, weight="bold"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                                fc=fill, ec="none"))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", color=color,
            fontsize=size, weight=weight, linespacing=1.15)


def _arrow(ax, x1, y1, x2, y2):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=18,
                                 color=MUTED, lw=2))


def workflow(highlight: set[str]) -> bytes:
    """The 7-stage workflow; stages whose name is in `highlight` are filled blue."""
    fig, ax = plt.subplots(figsize=(16, 2.0))
    w, gap = 2.35, 0.35
    for i, stage in enumerate(WORKFLOW):
        x = i * (w + gap)
        on = stage.replace("\n", " ") in highlight
        _box(ax, x, 0, w, 1.2, stage, BLUE if on else PALE, "white" if on else MUTED, size=13)
        if i:
            _arrow(ax, x - gap + 0.04, 0.6, x - 0.04, 0.6)
    ax.set_xlim(-0.1, len(WORKFLOW) * (w + gap))
    ax.set_ylim(-0.15, 1.35)
    ax.axis("off")
    return _png(fig)


def venn() -> bytes:
    fig, ax = plt.subplots(figsize=(7, 6))
    spots = [((-0.75, 0.45), BLUE, "Math &\nStatistics"),
             ((0.75, 0.45), ORANGE, "Programming"),
             ((0, -0.85), AQUA, "Domain\nknowledge")]
    for (x, y), c, label in spots:
        ax.add_patch(Circle((x, y), 1.25, fc=c, alpha=0.28, ec=c, lw=2.5))
        lx, ly = x * 1.45, y * 1.45 if y > 0 else y * 1.5
        ax.text(lx, ly, label, ha="center", va="center", fontsize=16, weight="bold", color=INK)
    ax.text(0, 0.05, "Data\nScience", ha="center", va="center", fontsize=17, weight="bold", color=INK)
    ax.set_xlim(-2.4, 2.4)
    ax.set_ylim(-2.4, 2.0)
    ax.set_aspect("equal")
    ax.axis("off")
    return _png(fig)


def nested() -> bytes:
    fig, ax = plt.subplots(figsize=(10, 6))
    layers = [(9.6, 5.6, BLUE, 0.12, "Artificial Intelligence",
               "computers doing 'smart' tasks\n(even with hand-written rules)", 2.4),
              (7.0, 4.2, ORANGE, 0.20, "Machine Learning",
               "learns patterns from data\n(spam filter, Netflix picks)", 1.0),
              (4.6, 2.3, AQUA, 0.35, "Deep Learning",
               "huge neural networks\n(Face ID, ChatGPT, Claude)", -1.05)]
    for w, h, c, a, title, desc, ty in layers:
        ax.add_patch(Ellipse((0, -(5.6 - h) / 2), w, h, fc=c, alpha=a, ec=c, lw=2.5))
        ax.text(0, ty, title, ha="center", va="center", fontsize=17, weight="bold", color=INK)
        ax.text(0, ty - 0.55, desc, ha="center", va="center", fontsize=12, color=MUTED)
    ax.set_xlim(-5, 5)
    ax.set_ylim(-3, 3)
    ax.set_aspect("equal")
    ax.axis("off")
    return _png(fig)


def ml_frame() -> bytes:
    """Data in -> model -> prediction out, with the training loop underneath."""
    fig, ax = plt.subplots(figsize=(13, 3.6))
    _box(ax, 0, 1.6, 3.2, 1.3, "Data in\n(examples)", PALE, INK)
    _box(ax, 4.4, 1.6, 3.2, 1.3, "Model\n(learned pattern)", BLUE, "white")
    _box(ax, 8.8, 1.6, 3.2, 1.3, "Prediction out", PALE, INK)
    _arrow(ax, 3.25, 2.25, 4.35, 2.25)
    _arrow(ax, 7.65, 2.25, 8.75, 2.25)
    ax.text(6.0, 0.75, "Training: show the model thousands of examples with the right answers;\n"
                       "it adjusts itself until its predictions match.",
            ha="center", va="center", fontsize=14, color=MUTED, style="italic")
    ax.set_xlim(-0.2, 12.2)
    ax.set_ylim(0.2, 3.1)
    ax.axis("off")
    return _png(fig)


def split() -> bytes:
    fig, ax = plt.subplots(figsize=(13, 2.6))
    _box(ax, 0, 0.6, 7.9, 1.1, "Training set (80%)\nthe model learns from these", BLUE, "white", size=15)
    _box(ax, 8.1, 0.6, 1.9, 1.1, "Test set (20%)\nthe final exam", ORANGE, "white", size=13)
    ax.text(5.0, 0.15, "The model never sees the test set while learning, so the test score is honest.",
            ha="center", fontsize=13, color=MUTED, style="italic")
    ax.set_xlim(-0.1, 10.1)
    ax.set_ylim(0, 1.8)
    ax.axis("off")
    return _png(fig)
