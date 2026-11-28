"""Figures for the 'AI & ML in real life' examples (Session 1).

These are ILLUSTRATIONS built from made-up numbers, each labeled as such on the figure.
They show the *shape* of each problem (what goes in, what comes out), not real company data.
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle

from concepts import CLASS3, LIGHT_BLUE, RED, _off
from diagrams import AQUA, BLUE, INK, MUTED, ORANGE, PALE, SURFACE, YELLOW, _png

SIZE = (7.2, 4.9)


def _tag(fig, text="illustration · made-up numbers"):
    fig.text(0.99, 0.01, text, ha="right", va="bottom", fontsize=9, color=MUTED, style="italic")


def recommendations() -> bytes:
    users = ["You", "Ana", "Ben", "Chen", "Dee"]
    songs = ["Song A", "Song B", "Song C", "Song D", "Song E"]
    m = np.array([[5, 4, np.nan, 1, np.nan],
                  [5, 5, 4, 1, 2],
                  [4, 5, 5, 2, 1],
                  [1, 2, 1, 5, 4],
                  [2, 1, 2, 4, 5]], dtype=float)
    fig, ax = plt.subplots(figsize=SIZE)
    for i in range(5):
        for j in range(5):
            v = m[i, j]
            if np.isnan(v):
                ax.add_patch(Rectangle((j, 4 - i), 1, 1, fc="#fff4d6", ec="white", lw=3))
                ax.text(j + 0.5, 4 - i + 0.5, "?", ha="center", va="center", fontsize=22, weight="bold", color=ORANGE)
            else:
                shade = plt.cm.Blues(0.15 + 0.17 * v)
                ax.add_patch(Rectangle((j, 4 - i), 1, 1, fc=shade, ec="white", lw=3))
                ax.text(j + 0.5, 4 - i + 0.5, "★" * int(v), ha="center", va="center", fontsize=9,
                        color="white" if v >= 4 else INK)
    ax.set_xticks(np.arange(5) + 0.5, songs, fontsize=11)
    ax.set_yticks(np.arange(5) + 0.5, users[::-1], fontsize=12)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xlim(0, 5); ax.set_ylim(0, 5)
    ax.set_title("You like what Ana & Ben like → recommend Song C", fontsize=13, weight="bold", loc="left")
    _tag(fig)
    return _png(fig)


def spam_words() -> bytes:
    words = ["FREE", "winner", "click here", "$$$", "meeting", "homework", "lunch"]
    spam = [62, 48, 55, 40, 3, 1, 2]
    ham = [4, 1, 3, 1, 35, 22, 28]
    y = np.arange(len(words))
    fig, ax = plt.subplots(figsize=SIZE)
    ax.barh(y + 0.2, spam, height=0.38, color=ORANGE, label="spam emails")
    ax.barh(y - 0.2, ham, height=0.38, color=BLUE, label="normal emails")
    ax.set_yticks(y, words, fontsize=12); ax.invert_yaxis()
    ax.set_xlabel("% of emails containing the word")
    ax.legend(frameon=False, fontsize=11, loc="lower right")
    ax.set_title("The model learns which clues point to spam", fontsize=13, weight="bold", loc="left")
    _tag(fig)
    return _png(fig)


def face_id() -> bytes:
    rng = np.random.default_rng(1)
    fig, ax = plt.subplots(figsize=SIZE)
    n = 1400
    t = rng.uniform(0, 2 * np.pi, n); r = np.sqrt(rng.uniform(0, 1, n))
    x, y = 0.8 * r * np.cos(t), 1.05 * r * np.sin(t)
    depth = 1 - r**2 + 0.25 * np.exp(-((x) ** 2 + (y + 0.05) ** 2) / 0.02)       # nose sticks out
    for ex in (-0.3, 0.3):
        depth -= 0.25 * np.exp(-((x - ex) ** 2 + (y - 0.3) ** 2) / 0.01)          # eye sockets
    sc = ax.scatter(x, y, c=depth, cmap="Blues", s=9, vmin=-0.2, vmax=1.2)
    ax.set_aspect("equal"); _off(ax)
    ax.set_xlim(-1.0, 2.6); ax.set_ylim(-1.2, 1.2)
    ax.text(1.0, 0.55, "30,000 invisible\ninfrared dots", fontsize=12, color=INK, weight="bold")
    ax.text(1.0, 0.05, "→ a 3-D depth map\n   of your face", fontsize=12, color=INK)
    ax.text(1.0, -0.55, "match? ", fontsize=13, color=INK, weight="bold")
    ax.text(1.75, -0.55, "YES ✓", fontsize=13, color=AQUA, weight="bold")
    ax.set_title("Darker = closer to the camera", fontsize=12, color=MUTED, loc="left")
    _tag(fig, "illustration")
    return _png(fig)


def maps_eta() -> bytes:
    h = np.arange(0, 24, 0.25)
    base = 22
    friday = base + 18 * np.exp(-((h - 8) ** 2) / 1.6) + 26 * np.exp(-((h - 17.3) ** 2) / 2.2)
    sunday = base + 6 * np.exp(-((h - 14) ** 2) / 8)
    fig, ax = plt.subplots(figsize=SIZE)
    ax.plot(h, friday, color=ORANGE, lw=3, label="Friday")
    ax.plot(h, sunday, color=BLUE, lw=3, label="Sunday")
    ax.axhline(base, color=MUTED, ls="--", lw=1.5)
    ax.text(0.3, base - 2.6, "with empty roads: 22 min", fontsize=10.5, color=MUTED)
    ax.annotate("Friday 5 pm:\n~48 min", xy=(17.3, 48), xytext=(9.8, 46), fontsize=12, weight="bold",
                arrowprops=dict(arrowstyle="-|>", color=INK))
    ax.set_xticks([0, 6, 12, 18, 24], ["12am", "6am", "noon", "6pm", "12am"])
    ax.set_ylabel("predicted trip time (min)"); ax.set_ylim(15, 55)
    ax.legend(frameon=False, fontsize=11, loc="upper left")
    ax.set_title("Same trip, different time → different prediction", fontsize=13, weight="bold", loc="left")
    _tag(fig)
    return _png(fig)


def fraud() -> bytes:
    rng = np.random.default_rng(4)
    amt = np.exp(rng.normal(3.3, 0.6, 160)); dist = np.abs(rng.normal(4, 3, 160))
    fig, ax = plt.subplots(figsize=SIZE)
    ax.scatter(dist, amt, s=30, color=BLUE, alpha=0.75, label="your usual purchases")
    ax.scatter([4200], [900], s=260, color=RED, marker="X", label="new purchase")
    ax.annotate("$900, 4,200 km away\n→ fraud alert!", xy=(4200, 900), xytext=(60, 500), fontsize=12,
                weight="bold", color=RED, arrowprops=dict(arrowstyle="-|>", color=RED))
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("distance from home (km, log scale)"); ax.set_ylabel("amount ($, log scale)")
    ax.legend(frameon=False, fontsize=11, loc="upper left")
    ax.set_title("It knows your normal pattern, and flags what doesn't fit", fontsize=12.5, weight="bold", loc="left")
    _tag(fig)
    return _png(fig)


def medical() -> bytes:
    rng = np.random.default_rng(7)
    n = 64
    yy, xx = np.mgrid[0:n, 0:n] / n
    img = np.exp(-(((xx - 0.5) ** 2 + (yy - 0.5) ** 2) / 0.09))
    img += 0.8 * np.exp(-(((xx - 0.36) ** 2 + (yy - 0.45) ** 2) / 0.0025))          # optic disc
    for _ in range(14):                                                                # spots
        cx, cy = rng.uniform(0.4, 0.75, 2)
        img -= 0.35 * np.exp(-(((xx - cx) ** 2 + (yy - cy) ** 2) / 0.0004))
    img += rng.normal(0, 0.03, img.shape)
    fig = plt.figure(figsize=SIZE)
    ax = fig.add_axes([0.0, 0.08, 0.46, 0.8])
    ax.imshow(img, cmap="inferno", vmin=-0.2, vmax=1.6)
    ax.add_patch(Circle((n * 0.57, n * 0.57), n * 0.22, fill=False, ec=AQUA, lw=2.5, ls="--"))
    _off(ax)
    ax.set_title("eye scan = a grid of numbers\n(pixel brightness)", fontsize=11.5, color=INK)
    ax2 = fig.add_axes([0.66, 0.2, 0.3, 0.55])
    labels = ["no disease", "mild", "severe"]
    probs = [0.06, 0.21, 0.73]
    ax2.barh(labels, probs, color=[PALE, YELLOW, RED])
    for i, p in enumerate(probs):
        ax2.text(p + 0.02, i, f"{p:.0%}", va="center", fontsize=12, weight="bold")
    ax2.set_xlim(0, 1); ax2.set_xticks([]); ax2.invert_yaxis()
    ax2.set_title("model output", fontsize=12, weight="bold")
    for s in ("top", "right", "bottom"):
        ax2.spines[s].set_visible(False)
    _tag(fig, "illustration · synthetic image")
    return _png(fig)


def weather() -> bytes:
    rng = np.random.default_rng(3)
    days = np.arange(1, 11)
    actual = 14 + 6 * np.sin(days / 2.2) + rng.normal(0, 1.0, 10)
    ml = actual + rng.normal(0, 0.9, 10) * np.linspace(0.6, 2.0, 10)
    trad = actual + rng.normal(0, 1.3, 10) * np.linspace(0.8, 2.8, 10)
    fig, ax = plt.subplots(figsize=SIZE)
    ax.plot(days, actual, color=INK, lw=3, marker="o", label="what really happened")
    ax.plot(days, ml, color=BLUE, lw=2.5, marker="s", label="ML forecast")
    ax.plot(days, trad, color=ORANGE, lw=2.5, ls="--", marker="^", label="traditional forecast")
    ax.fill_between(days, ml - np.linspace(0.5, 3, 10), ml + np.linspace(0.5, 3, 10), color=LIGHT_BLUE, alpha=0.6)
    ax.set_xlabel("days ahead"); ax.set_ylabel("temperature (°C)")
    ax.set_xticks(days)
    ax.legend(frameon=False, fontsize=10.5, loc="lower left")
    ax.set_title("Further ahead = less certain (shaded band)", fontsize=13, weight="bold", loc="left")
    _tag(fig)
    return _png(fig)


def self_driving() -> bytes:
    fig, ax = plt.subplots(figsize=SIZE)
    ax.add_patch(Rectangle((-1.5, -5), 3, 10, fc="#d9d9d4", ec="none"))
    ax.add_patch(Rectangle((1.5, -5), 3, 10, fc="#d9d9d4", ec="none"))
    for y in np.arange(-5, 5, 1.2):
        ax.plot([1.5, 1.5], [y, y + 0.6], color="white", lw=3)
    ax.add_patch(Rectangle((-5, -5), 3.5, 10, fc="#eef2e6", ec="none"))
    ax.add_patch(FancyBboxPatch((-0.55, -4.2), 1.1, 1.9, boxstyle="round,pad=0.05", fc=BLUE, ec="none"))
    ax.text(0, -3.25, "you", ha="center", va="center", color="white", fontsize=10, weight="bold")
    objs = [((2.4, 0.6), "car 97%", ORANGE, (0, -1.6)),
            ((-2.9, 0.9), "person 94%", RED, (1.3, -0.2)),
            ((-0.45, 2.6), "cyclist 91%", AQUA, (0, 0.9))]
    for (x, y), lab, col, (dx, dy) in objs:
        w, hgt = (1.1, 1.9) if "car" in lab else (0.7, 0.9)
        ax.add_patch(Rectangle((x - w / 2, y - hgt / 2), w, hgt, fill=False, ec=col, lw=2.5))
        ax.text(x, y + hgt / 2 + 0.25, lab, ha="center", fontsize=10.5, color=col, weight="bold")
        ax.add_patch(FancyArrowPatch((x, y), (x + dx, y + dy), arrowstyle="-|>", mutation_scale=16,
                                     color=col, lw=2, ls="--"))
    ax.text(5.2, 2.6, "1. detect", fontsize=12, weight="bold", color=INK)
    ax.text(5.2, 1.9, "what is around me?", fontsize=10.5, color=MUTED)
    ax.text(5.2, 0.8, "2. predict", fontsize=12, weight="bold", color=INK)
    ax.text(5.2, 0.1, "where will it move?", fontsize=10.5, color=MUTED)
    ax.text(5.2, -1.0, "3. plan", fontsize=12, weight="bold", color=INK)
    ax.text(5.2, -1.7, "slow down for the person", fontsize=10.5, color=MUTED)
    ax.set_xlim(-5, 9.5); ax.set_ylim(-5, 5); ax.set_aspect("equal")
    _off(ax)
    _tag(fig, "illustration")
    return _png(fig)


def next_word(prompt="The cat sat on the", words=("mat", "floor", "couch", "roof", "keyboard"),
              probs=(0.41, 0.19, 0.14, 0.08, 0.05), title=None) -> bytes:
    fig, ax = plt.subplots(figsize=SIZE)
    y = np.arange(len(words))
    colors = [BLUE] + [LIGHT_BLUE] * (len(words) - 1)
    ax.barh(y, probs, color=colors, height=0.6)
    ax.set_yticks(y, words, fontsize=13); ax.invert_yaxis()
    for i, p in enumerate(probs):
        ax.text(p + 0.01, i, f"{p:.0%}", va="center", fontsize=12)
    ax.set_xlim(0, max(probs) * 1.25); ax.set_xticks([])
    ax.spines["bottom"].set_visible(False)
    ax.set_title(title or f"“{prompt} ___”", fontsize=15, weight="bold", loc="left")
    ax.text(0, -0.9, "chance of each next word", fontsize=10.5, color=MUTED)
    _tag(fig)
    return _png(fig)


def chatgpt() -> bytes:
    return next_word()


def autocorrect() -> bytes:
    return next_word("See you", ("tomorrow", "soon", "later", "tonight", "there"),
                     (0.34, 0.22, 0.18, 0.12, 0.06))


def gender_shades() -> bytes:
    fig, ax = plt.subplots(figsize=SIZE)
    groups = ["lighter-skinned\nmen", "lighter-skinned\nwomen", "darker-skinned\nmen", "darker-skinned\nwomen"]
    approx = [0.3, 7.1, 12.0, 34.7]
    labels = ["<1%", "~7%", "~12%", "~35%"]
    bars = ax.bar(groups, approx, color=[BLUE, BLUE, BLUE, RED], width=0.6)
    for b, v, lab in zip(bars, approx, labels):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.8, lab, ha="center", fontsize=13, weight="bold")
    ax.set_ylabel("error rate (IBM's system)"); ax.set_ylim(0, 42)
    ax.tick_params(axis="x", labelsize=11)
    ax.set_title("Gender Shades study (2018): who gets misclassified", fontsize=12.5, weight="bold", loc="left")
    _tag(fig, "approximate values from the published study")
    return _png(fig)
