"""Concept figures (rendered at build time) that explain ideas rather than show analysis.

Each function returns PNG bytes. Real course data is used where it helps; otherwise a
small synthetic example with a fixed seed so the figure never changes between builds.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch, Rectangle

from diagrams import AQUA, BLUE, INK, MUTED, ORANGE, PALE, SURFACE, YELLOW, _arrow, _box, _png

DATA = Path(__file__).resolve().parent.parent / "data"
RED = "#d03b3b"
LIGHT_BLUE = "#cde2fb"
CLASS3 = [BLUE, ORANGE, AQUA]

plt.rcParams.update({"font.size": 13, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.facecolor": SURFACE, "axes.edgecolor": MUTED})


def _penguins():
    return pd.read_csv(DATA / "penguins.csv").dropna()


def _iris():
    return pd.read_csv(DATA / "iris.csv")


def _off(ax):
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


# ====================================================================== Session 1

def table_anatomy() -> bytes:
    """An annotated slice of the penguin table: observation, feature, target, value types."""
    df = _penguins()[["species", "island", "bill_length_mm", "flipper_length_mm", "body_mass_g", "sex"]]
    rows = df.iloc[[0, 1, 150, 230]].reset_index(drop=True)
    cols = ["island", "bill_length_mm", "flipper_length_mm", "body_mass_g", "sex", "species"]
    fig, ax = plt.subplots(figsize=(14, 5.2))
    cw, rh, x0, y0 = 2.45, 0.62, 0.6, 3.2
    for j, c in enumerate(cols):
        fill = ORANGE if c == "species" else BLUE
        ax.add_patch(Rectangle((x0 + j * cw, y0), cw, rh, fc=fill, ec="white", lw=2))
        ax.text(x0 + j * cw + cw / 2, y0 + rh / 2, c, ha="center", va="center", color="white",
                fontsize=9.5, weight="bold")
    for i in range(len(rows)):
        y = y0 - (i + 1) * rh
        hl = i == 1
        for j, c in enumerate(cols):
            fill = "#ffe9a8" if hl else ("#fde3d6" if c == "species" else "white")
            ax.add_patch(Rectangle((x0 + j * cw, y), cw, rh, fc=fill, ec=PALE, lw=1.5))
            v = rows.loc[i, c]
            ax.text(x0 + j * cw + cw / 2, y + rh / 2, f"{v:g}" if isinstance(v, float) else str(v),
                    ha="center", va="center", fontsize=12, color=INK)
        ax.text(x0 - 0.15, y + rh / 2, str(i), ha="right", va="center", fontsize=11, color=MUTED)
    # annotations
    ax.annotate("one ROW = one observation\n(one penguin)", xy=(x0 + 6 * cw, y0 - 1.5 * rh),
                xytext=(x0 + 6 * cw + 0.4, y0 - 2.2 * rh), fontsize=12.5, color=INK,
                arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=1.8))
    ax.annotate("FEATURES: what we know\n(inputs, X)", xy=(x0 + 2.5 * cw, y0 + rh), xytext=(x0 + 1.2 * cw, y0 + 2.0 * rh),
                fontsize=12.5, color=BLUE, weight="bold", ha="center",
                arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=1.8))
    ax.annotate("TARGET: what we want\nto predict (y)", xy=(x0 + 5.5 * cw, y0 + rh), xytext=(x0 + 5.0 * cw, y0 + 2.0 * rh),
                fontsize=12.5, color=ORANGE, weight="bold", ha="center",
                arrowprops=dict(arrowstyle="-|>", color=ORANGE, lw=1.8))
    ax.text(x0, y0 - 5.0 * rh, "Each cell is one VALUE.  Numeric: 39.1, 181, 3750      Categorical: Torgersen, MALE, Adelie",
            fontsize=15, color=MUTED)
    ax.text(x0 - 0.15, y0 + rh + 0.12, "index", ha="right", fontsize=10, color=MUTED)
    ax.set_xlim(-0.2, x0 + 6 * cw + 3.2)
    ax.set_ylim(y0 - 5.4 * rh, y0 + 3.0 * rh)
    _off(ax)
    return _png(fig)


def variable_types() -> bytes:
    fig, ax = plt.subplots(figsize=(13, 4.6))
    _box(ax, 4.6, 3.4, 3.4, 0.9, "Variables (columns)", INK, "white", size=15)
    _box(ax, 0.8, 1.9, 4.4, 0.9, "Numeric\n(numbers you can do math on)", BLUE, "white", size=12.5)
    _box(ax, 7.4, 1.9, 4.4, 0.9, "Categorical\n(labels / groups)", ORANGE, "white", size=12.5)
    _arrow(ax, 5.6, 3.38, 3.4, 2.85); _arrow(ax, 7.0, 3.38, 9.2, 2.85)
    leaves = [(0.0, BLUE, "Continuous", "any value in a range\nbody_mass_g, age, fare"),
              (3.1, BLUE, "Discrete", "counts\nparty size, siblings aboard"),
              (6.6, ORANGE, "Nominal", "no order\nisland, species, sex"),
              (9.7, ORANGE, "Ordinal", "has an order\nticket class 1st > 2nd > 3rd")]
    for x, c, title, desc in leaves:
        ax.add_patch(FancyBboxPatch((x, 0.0), 2.9, 1.4, boxstyle="round,pad=0.02,rounding_size=0.1",
                                    fc="white", ec=c, lw=2.2))
        ax.text(x + 1.45, 1.05, title, ha="center", fontsize=13.5, weight="bold", color=c)
        ax.text(x + 1.45, 0.45, desc, ha="center", va="center", fontsize=11, color=INK)
    for x in (1.45, 4.55):
        _arrow(ax, 3.0, 1.88, x, 1.45)
    for x in (8.05, 11.15):
        _arrow(ax, 9.6, 1.88, x, 1.45)
    ax.set_xlim(-0.2, 12.8); ax.set_ylim(-0.2, 4.45)
    _off(ax)
    return _png(fig)


def ml_types() -> bytes:
    """Supervised vs unsupervised vs reinforcement, each as a tiny picture."""
    rng = np.random.default_rng(3)
    centers = [(2, 2), (6, 5.5), (7, 1.8)]
    pts = [rng.normal(c, 0.75, size=(25, 2)) for c in centers]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    ax = axes[0]
    for p, col, lab in zip(pts, CLASS3, ["cat", "dog", "bird"]):
        ax.scatter(p[:, 0], p[:, 1], s=45, color=col, label=lab, edgecolor="white", lw=0.8)
    ax.legend(fontsize=11, loc="upper left", frameon=False)
    ax.set_title("Supervised\nexamples come WITH answers (labels)", fontsize=13.5, weight="bold")
    ax.text(0.5, -0.12, "→ learn to predict the label\n(classification, regression)", transform=ax.transAxes,
            ha="center", va="top", fontsize=12, color=MUTED)
    ax = axes[1]
    allp = np.vstack(pts)
    ax.scatter(allp[:, 0], allp[:, 1], s=45, color="#9a9890", edgecolor="white", lw=0.8)
    for c in centers:
        ax.add_patch(plt.Circle(c, 1.9, fill=False, ls="--", lw=2, color=INK))
    ax.set_title("Unsupervised\nNO answers given", fontsize=13.5, weight="bold")
    ax.text(0.5, -0.12, "→ find groups / structure on its own\n(clustering: customer types)", transform=ax.transAxes,
            ha="center", va="top", fontsize=12, color=MUTED)
    for a in axes[:2]:
        a.set_xticks([]); a.set_yticks([]); a.set_xlim(-1, 10); a.set_ylim(-1, 8.5); a.set_aspect("equal")
    ax = axes[2]
    _box(ax, 0.5, 5.2, 4, 1.4, "Agent\n(game player, robot)", BLUE, "white", size=12.5)
    _box(ax, 0.5, 1.0, 4, 1.4, "Environment\n(the game, the world)", PALE, INK, size=12.5)
    _arrow(ax, 4.6, 5.9, 5.6, 5.9); _arrow(ax, 5.6, 5.9, 5.6, 1.7); _arrow(ax, 5.6, 1.7, 4.6, 1.7)
    ax.text(5.8, 3.8, "action", fontsize=12, color=INK, rotation=-90, va="center")
    _arrow(ax, 0.3, 2.45, 0.3, 5.15)
    ax.text(0.1, 3.8, "reward +1 / −1", fontsize=12, color=INK, rotation=90, va="center", ha="right")
    ax.set_xlim(-1.4, 7); ax.set_ylim(0, 7.5)
    _off(ax)
    ax.set_title("Reinforcement\nlearn by trial, error and rewards", fontsize=13.5, weight="bold")
    ax.text(0.5, -0.12, "→ game-playing AIs, robots\n(AlphaGo)", transform=ax.transAxes, ha="center",
            va="top", fontsize=12, color=MUTED)
    fig.tight_layout()
    return _png(fig)


def chart_guide() -> bytes:
    """Which chart answers which question - drawn with the real penguin data."""
    df = _penguins()
    order = ["Adelie", "Chinstrap", "Gentoo"]
    fig, axes = plt.subplots(1, 4, figsize=(17, 4.4))
    axes[0].hist(df["body_mass_g"], bins=20, color=BLUE, edgecolor="white")
    axes[0].set_title("HISTOGRAM\nhow is ONE number spread?", fontsize=13, weight="bold")
    axes[0].set_xlabel("body mass (g)")
    counts = df["species"].value_counts().reindex(order)
    axes[1].bar(order, counts, color=BLUE, width=0.6)
    axes[1].set_title("BAR\ncompare groups (counts, averages)", fontsize=13, weight="bold")
    axes[1].set_ylabel("penguins")
    for sp, col in zip(order, CLASS3):
        d = df[df.species == sp]
        axes[2].scatter(d.flipper_length_mm, d.body_mass_g, s=14, color=col, label=sp)
    axes[2].legend(fontsize=9, frameon=False, loc="upper left")
    axes[2].set_title("SCATTER\ndo TWO numbers move together?", fontsize=13, weight="bold")
    axes[2].set_xlabel("flipper (mm)"); axes[2].set_ylabel("mass (g)")
    axes[3].boxplot([df[df.species == s].body_mass_g for s in order], tick_labels=order, widths=0.5,
                    patch_artist=True, boxprops=dict(facecolor=LIGHT_BLUE, color=BLUE),
                    medianprops=dict(color=INK, lw=2))
    axes[3].set_title("BOX PLOT\ncompare spreads across groups", fontsize=13, weight="bold")
    for a in axes:
        a.tick_params(labelsize=10)
    fig.tight_layout()
    return _png(fig)


# ---- the Session 1 "sneak peek" decision tree, drawn from the real fitted model

PENGUIN_FEATURES = ["bill_length_mm", "bill_depth_mm", "flipper_length_mm"]
MYSTERY = {"bill_length_mm": 47.5, "bill_depth_mm": 14.8, "flipper_length_mm": 215}
_NICE = {"bill_length_mm": "bill length", "bill_depth_mm": "bill depth", "flipper_length_mm": "flipper length"}


def _penguin_tree():
    """Exactly the model fitted on the slide: same data, features and settings."""
    from sklearn.tree import DecisionTreeClassifier
    df = _penguins()
    return DecisionTreeClassifier(max_depth=3, random_state=0).fit(df[PENGUIN_FEATURES], df["species"])


def penguin_tree(follow_mystery: bool = False) -> bytes:
    """Flowchart of the fitted depth-3 tree. With follow_mystery, the mystery penguin's path is highlighted."""
    model = _penguin_tree()
    t = model.tree_
    left, right, feat, thr = t.children_left, t.children_right, t.feature, t.threshold
    colors = dict(zip(["Adelie", "Chinstrap", "Gentoo"], CLASS3))

    # layout: leaves evenly spaced left to right, each parent centred over its children
    pos, depth, leaves = {}, {}, []

    def walk(n, d):
        depth[n] = d
        if left[n] == -1:
            leaves.append(n); pos[n] = len(leaves) - 1
        else:
            walk(left[n], d + 1); walk(right[n], d + 1)
            pos[n] = (pos[left[n]] + pos[right[n]]) / 2
    walk(0, 0)
    dx, dy = 2.55, 1.9
    xy = {n: (pos[n] * dx, -depth[n] * dy) for n in pos}

    path = set()
    if follow_mystery:
        row = pd.DataFrame({k: [v] for k, v in MYSTERY.items()})[PENGUIN_FEATURES]
        path = set(model.decision_path(row).indices)
    fade = lambda n: follow_mystery and n not in path

    fig, ax = plt.subplots(figsize=(17, 7.2))
    # edges first, so boxes sit on top
    for n in pos:
        if left[n] == -1:
            continue
        x, y = xy[n]
        for child, word in ((left[n], "yes"), (right[n], "no")):
            cx, cy = xy[child]
            on = n in path and child in path
            ax.plot([x, cx], [y - 0.56, cy + 0.5], color=INK if on else (PALE if follow_mystery else MUTED),
                    lw=4.5 if on else 2, zorder=1, solid_capstyle="round")
            mx, my = (x + cx) / 2, (y + cy) / 2
            ax.text(mx + (-0.18 if word == "yes" else 0.18), my + 0.05, word, ha="right" if word == "yes" else "left",
                    va="center", fontsize=14, weight="bold",
                    color=(INK if on else "#b9b7b1") if follow_mystery else MUTED, zorder=2)
    for n in pos:
        x, y = xy[n]
        counts = t.value[n][0] * t.n_node_samples[n] if t.value[n][0].sum() <= 1.0001 else t.value[n][0]
        total = int(round(counts.sum()))
        a = 0.28 if fade(n) else 1.0
        if left[n] != -1:   # question node
            w, h = 2.3, 1.12
            name = _NICE[PENGUIN_FEATURES[feat[n]]]
            box = FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                                 fc="white", ec=INK if n in path else MUTED, lw=3.5 if n in path else 1.8,
                                 alpha=a, zorder=3)
            ax.add_patch(box)
            ax.text(x, y + 0.17, f"{name}\n≤ {thr[n]:g} mm?", ha="center", va="center", fontsize=15.5,
                    weight="bold", color=INK, alpha=a, zorder=4, linespacing=1.1)
            ax.text(x, y - 0.38, f"{total} penguins", ha="center", va="center", fontsize=12,
                    color=MUTED, alpha=a, zorder=4)
        else:               # leaf = answer
            w, h = 2.2, 1.0
            species = model.classes_[counts.argmax()]
            box = FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.14",
                                 fc=colors[species], ec=INK if n in path else "none", lw=4,
                                 alpha=a, zorder=3)
            ax.add_patch(box)
            ax.text(x, y + 0.14, species, ha="center", va="center", fontsize=17, weight="bold",
                    color="white", alpha=a, zorder=4)
            ax.text(x, y - 0.22, f"{int(round(counts.max()))} of {total}", ha="center",
                    va="center", fontsize=13, color="white", alpha=a, zorder=4)

    if follow_mystery:   # spell out each answer next to the highlighted path
        for n in sorted(path, key=lambda k: depth[k]):
            if left[n] == -1:
                continue
            col = PENGUIN_FEATURES[feat[n]]
            v = MYSTERY[col]
            ans = "yes" if v <= thr[n] else "no"
            x, y = xy[n]
            ax.text(x + 1.42, y + 0.1, f"mystery penguin:\n{_NICE[col]} = {v:g} mm  →  {ans.upper()}",
                    ha="left", va="center", fontsize=14.5, color=INK, linespacing=1.3,
                    bbox=dict(boxstyle="round,pad=0.35", fc="#ffe9a8", ec="none"), zorder=5)
    else:
        x0, y0 = xy[0]
        ax.text(x0 - 1.45, y0 + 0.05, "START\nhere  →", ha="right", va="center", fontsize=15,
                weight="bold", color=BLUE)
        ax.text(xy[leaves[0]][0] - 1.1, xy[leaves[0]][1] - 0.85,
                "Colored boxes are ANSWERS.  \"133 of 134\" = of the 134 training penguins that ended up there, 133 were that species.",
                ha="left", va="center", fontsize=13.5, color=MUTED)

    xs = [p[0] for p in xy.values()]; ys = [p[1] for p in xy.values()]
    ax.set_xlim(min(xs) - 1.3, max(xs) + 1.3)
    ax.set_ylim(min(ys) - (1.1 if not follow_mystery else 0.6), max(ys) + 0.65)
    _off(ax)
    return _png(fig)


def penguin_tree_map() -> bytes:
    """The tree's first two questions drawn as cuts on a scatter plot."""
    model = _penguin_tree()
    t = model.tree_
    f0, cut0 = PENGUIN_FEATURES[t.feature[0]], t.threshold[0]               # flipper length
    r = t.children_right[0]
    f1, cut1 = PENGUIN_FEATURES[t.feature[r]], t.threshold[r]               # bill depth (long-flipper side)
    assert (f0, f1) == ("flipper_length_mm", "bill_depth_mm"), (f0, f1)
    df = _penguins()
    fig, ax = plt.subplots(figsize=(9.5, 7.4))
    for sp, col in zip(["Adelie", "Chinstrap", "Gentoo"], CLASS3):
        d = df[df.species == sp]
        ax.scatter(d[f0], d[f1], s=42, color=col, label=sp, alpha=0.85, edgecolor="white", lw=0.5)
    x_lo, x_hi = df[f0].min() - 3, df[f0].max() + 3
    y_lo, y_hi = df[f1].min() - 0.6, df[f1].max() + 0.6
    ax.axvline(cut0, color=INK, lw=3)
    ax.plot([cut0, x_hi], [cut1, cut1], color=INK, lw=3, ls="--")
    ax.add_patch(Rectangle((cut0, y_lo), x_hi - cut0, cut1 - y_lo, fc=AQUA, alpha=0.12, ec="none"))
    label = dict(fontsize=17, weight="bold", color=INK, zorder=6,
                 bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="none", alpha=0.85))
    ax.text(cut0 + 0.6, y_hi - 0.25, f"Question 1:\nflipper ≤ {cut0:g}?", va="top", **label)
    ax.text(x_hi - 0.5, cut1 + 0.2, f"Question 2:\nbill depth ≤ {cut1:g}?", ha="right", va="bottom", **label)
    ax.text(x_hi - 0.5, y_lo + 0.3, "→ Gentoo", fontsize=20, weight="bold", color=AQUA, ha="right")
    ax.text(x_lo + 1, y_lo + 0.3, "short flippers: more questions\nabout the bill (Adelie or Chinstrap)",
            fontsize=15, color=MUTED)
    ax.scatter([MYSTERY[f0]], [MYSTERY[f1]], marker="*", s=650, color="black", zorder=5, label="mystery penguin")
    ax.set_xlim(x_lo, x_hi); ax.set_ylim(y_lo, y_hi)
    ax.set_xlabel("flipper length (mm)", fontsize=17); ax.set_ylabel("bill depth (mm)", fontsize=17)
    ax.tick_params(labelsize=15)
    ax.legend(loc="upper left", fontsize=15, frameon=True)
    fig.tight_layout()
    return _png(fig)


# ====================================================================== Session 2

def missing_kinds() -> bytes:
    fig, ax = plt.subplots(figsize=(14, 3.6))
    kinds = [("Completely at random", "a page of the passenger list got\nwet and is unreadable",
              "safe to drop or fill", AQUA),
             ("Related to OTHER columns", "3rd-class ages were recorded\nless often than 1st-class ages",
              "fill using the related column", YELLOW),
             ("Related to the value ITSELF", "people with very high income\nskip the income question",
              "risky: dropping skews results", RED)]
    for i, (title, ex, action, col) in enumerate(kinds):
        x = i * 4.7
        ax.add_patch(FancyBboxPatch((x, 0), 4.3, 3.0, boxstyle="round,pad=0.02,rounding_size=0.12",
                                    fc="white", ec=col, lw=3))
        ax.text(x + 2.15, 2.5, title, ha="center", fontsize=14, weight="bold", color=INK)
        ax.text(x + 2.15, 1.55, ex, ha="center", va="center", fontsize=12, color=MUTED, style="italic")
        ax.text(x + 2.15, 0.45, action, ha="center", fontsize=12.5, color=INK, weight="bold")
    ax.set_xlim(-0.1, 14.0); ax.set_ylim(-0.1, 3.1)
    _off(ax)
    return _png(fig)


def boxplot_anatomy() -> bytes:
    rng = np.random.default_rng(7)
    data = np.concatenate([rng.normal(30, 8, 200), [68, 74, 2]])
    q1, med, q3 = np.percentile(data, [25, 50, 75])
    iqr = q3 - q1
    lo = data[data >= q1 - 1.5 * iqr].min(); hi = data[data <= q3 + 1.5 * iqr].max()
    fig, ax = plt.subplots(figsize=(13, 4.6))
    ax.boxplot(data, vert=False, widths=0.45, patch_artist=True, positions=[1],
               boxprops=dict(facecolor=LIGHT_BLUE, color=BLUE, lw=2), medianprops=dict(color=INK, lw=3),
               whiskerprops=dict(color=BLUE, lw=2), capprops=dict(color=BLUE, lw=2),
               flierprops=dict(marker="o", markerfacecolor=RED, markeredgecolor=RED, markersize=9))
    notes = [(q1, "Q1 (25%)", 1.45), (med, "median (50%)", 1.62), (q3, "Q3 (75%)", 1.45),
             (lo, "whisker: lowest value\nwithin 1.5 × IQR", 0.45), (hi, "whisker: highest value\nwithin 1.5 × IQR", 0.45)]
    for x, label, y in notes:
        ax.annotate(label, xy=(x, 1.25 if y > 1 else 0.85), xytext=(x, y), ha="center", fontsize=12,
                    arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=1.5))
    ax.annotate("", xy=(q1, 1.85), xytext=(q3, 1.85), arrowprops=dict(arrowstyle="<->", color=ORANGE, lw=2))
    ax.text((q1 + q3) / 2, 1.92, "IQR = middle 50% of the data", ha="center", fontsize=12, color=ORANGE, weight="bold")
    ax.annotate("outliers: beyond the whiskers", xy=(74, 1.0), xytext=(56, 0.35), fontsize=12, color=RED,
                arrowprops=dict(arrowstyle="-|>", color=RED, lw=1.5))
    ax.set_ylim(0.15, 2.1); ax.set_yticks([]); ax.set_xlabel("value")
    ax.spines["left"].set_visible(False)
    return _png(fig)


def iqr_multiplier() -> bytes:
    """A bell curve with the 1.5 x IQR fences: why 1.5 keeps about 99.3% of normal data."""
    x = np.linspace(-4.3, 4.3, 800)
    pdf = np.exp(-x ** 2 / 2) / np.sqrt(2 * np.pi)
    q, fence = 0.6745, 0.6745 + 1.5 * 1.349
    fig, ax = plt.subplots(figsize=(9, 6.4))
    ax.plot(x, pdf, color=INK, lw=2.5)
    ax.fill_between(x, pdf, where=abs(x) <= fence, color=LIGHT_BLUE)
    ax.fill_between(x, pdf, where=abs(x) <= q, color=BLUE, alpha=0.55)
    for s in (-1, 1):
        ax.fill_between(x, pdf, where=s * x >= fence, color=RED)
        ax.plot([s * fence] * 2, [0, 0.25], color=RED, lw=2.5, ls="--")
        ax.text(s * fence, 0.262, "fence", ha="center", color=RED, fontsize=16, weight="bold")
        ax.plot([s * q] * 2, [-0.075, 0.318], color=BLUE, lw=1.6)
        ax.annotate("", xy=(s * fence, -0.055), xytext=(s * q, -0.055),
                    arrowprops=dict(arrowstyle="<->", color=ORANGE, lw=2.5))
        ax.text(s * (q + fence) / 2, -0.098, "1.5 × IQR", ha="center", color=ORANGE, fontsize=16, weight="bold")
        ax.text(s * 3.5, 0.055, "0.35%", ha="center", color=RED, fontsize=15, weight="bold")
    ax.annotate("", xy=(q, -0.055), xytext=(-q, -0.055), arrowprops=dict(arrowstyle="<->", color=BLUE, lw=2.5))
    ax.text(0, -0.098, "IQR", ha="center", color=BLUE, fontsize=16, weight="bold")
    ax.text(0, 0.15, "middle\n50%", ha="center", va="center", fontsize=17, weight="bold", color=INK)
    ax.text(-q - 0.08, 0.335, "Q1", ha="right", fontsize=15, color=BLUE); ax.text(q + 0.08, 0.335, "Q3", fontsize=15, color=BLUE)
    ax.set_ylim(-0.12, 0.43); ax.set_yticks([]); ax.spines["left"].set_visible(False)
    ax.set_xticks(range(-4, 5)); ax.tick_params(labelsize=14)
    ax.set_xlabel("standard deviations from the mean", fontsize=15)
    ax.set_title("1.5 × IQR keeps about 99.3% of bell-shaped data", fontsize=17, weight="bold")
    return _png(fig)


def correlation_gallery() -> bytes:
    rng = np.random.default_rng(11)
    x = rng.normal(0, 1, 150)
    x = (x - x.mean()) / x.std()
    fig, axes = plt.subplots(1, 6, figsize=(18, 3.6))
    for ax, r in zip(axes[:5], [-0.9, -0.5, 0.0, 0.5, 0.9]):
        e = rng.normal(0, 1, 150)
        e = e - e.mean() - (e @ x / (x @ x)) * x          # noise with zero correlation to x
        e = e / e.std()
        y = r * x + np.sqrt(1 - r**2) * e                 # exact correlation r
        ax.scatter(x, y, s=12, color=BLUE)
        rv = np.corrcoef(x, y)[0, 1]
        ax.set_title(f"r = {0.0 if abs(rv) < 0.005 else rv:+.2f}", fontsize=14, weight="bold")
    xu = rng.uniform(-2, 2, 150); yu = xu**2 + rng.normal(0, 0.25, 150)
    axes[5].scatter(xu, yu, s=12, color=ORANGE)
    axes[5].set_title(f"r = {np.corrcoef(xu, yu)[0, 1]:+.2f} (!)", fontsize=14, weight="bold", color=ORANGE)
    axes[5].set_xlabel("strong pattern, but\nnot a straight line", fontsize=11, color=ORANGE)
    for ax in axes:
        ax.set_xticks([]); ax.set_yticks([])
    axes[0].set_xlabel("strong negative", fontsize=11); axes[1].set_xlabel("weak negative", fontsize=11)
    axes[2].set_xlabel("no linear relation", fontsize=11); axes[3].set_xlabel("weak positive", fontsize=11)
    axes[4].set_xlabel("strong positive", fontsize=11)
    fig.tight_layout()
    return _png(fig)


def confounder() -> bytes:
    fig, ax = plt.subplots(figsize=(12, 4.2))
    _box(ax, 4.0, 2.6, 4.0, 1.1, "Hot weather\n(the hidden cause)", YELLOW, INK, size=14)
    _box(ax, 0.0, 0.0, 3.8, 1.1, "Ice cream sales ↑", BLUE, "white", size=14)
    _box(ax, 8.2, 0.0, 3.8, 1.1, "Shark attacks ↑", ORANGE, "white", size=14)
    _arrow(ax, 4.8, 2.55, 2.6, 1.15); _arrow(ax, 7.2, 2.55, 9.4, 1.15)
    ax.text(2.6, 2.05, "causes", fontsize=12, color=MUTED, style="italic")
    ax.text(8.6, 2.05, "causes", fontsize=12, color=MUTED, style="italic")
    ax.plot([3.9, 8.1], [0.55, 0.55], ls=(0, (4, 4)), color=RED, lw=2.5)
    ax.text(6.0, 1.35, "correlated, but NOT cause & effect", ha="center", fontsize=12.5, color=RED, weight="bold")
    ax.set_xlim(-0.2, 12.2); ax.set_ylim(-0.2, 3.9)
    _off(ax)
    return _png(fig)


# ====================================================================== Session 3

def distributions() -> bytes:
    rng = np.random.default_rng(5)
    sym = rng.normal(50, 10, 4000)
    skew = rng.gamma(2.0, 9, 4000) + 10
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.4))
    for ax, d, title in [(axes[0], sym, "Symmetric: mean ≈ median"),
                         (axes[1], skew, "Right-skewed: mean pulled right")]:
        ax.hist(d, bins=50, color="#9ec5f4", edgecolor="white")
        ax.axvline(d.mean(), color=ORANGE, lw=3, label=f"mean {d.mean():.0f}")
        ax.axvline(np.median(d), color=INK, lw=3, ls="--", label=f"median {np.median(d):.0f}")
        ax.legend(fontsize=11, frameon=False); ax.set_yticks([])
        ax.set_title(title, fontsize=13.5, weight="bold")
    axes[1].set_xlabel("e.g. incomes, house prices, tips", fontsize=11)
    ax = axes[2]
    xs = np.linspace(20, 80, 400); ys = np.exp(-((xs - 50) ** 2) / (2 * 10**2))
    ax.plot(xs, ys, color=BLUE, lw=2.5)
    ax.fill_between(xs, ys, where=(xs >= 40) & (xs <= 60), color=LIGHT_BLUE)
    ax.fill_between(xs, ys, where=((xs >= 30) & (xs < 40)) | ((xs > 60) & (xs <= 70)), color="#eef4fc")
    ax.text(50, 0.45, "68%\nwithin 1 std", ha="center", fontsize=12.5, weight="bold")
    ax.text(50, 0.06, "95% within 2 std", ha="center", fontsize=11, color=MUTED)
    ax.set_xticks([30, 40, 50, 60, 70], ["−2σ", "−1σ", "mean", "+1σ", "+2σ"])
    ax.set_yticks([]); ax.set_title("Standard deviation (σ) = typical spread", fontsize=13.5, weight="bold")
    fig.tight_layout()
    return _png(fig)


def _tips_line():
    tips = pd.read_csv(DATA / "tips.csv").sample(22, random_state=4)
    m, b = np.polyfit(tips.total_bill, tips.tip, 1)
    return tips, m, b


def residuals() -> bytes:
    tips, m, b = _tips_line()
    fig, ax = plt.subplots(figsize=(11, 5))
    xs = np.array([tips.total_bill.min() - 1, tips.total_bill.max() + 1])
    for _, r in tips.iterrows():
        ax.plot([r.total_bill] * 2, [r.tip, m * r.total_bill + b], color=RED, lw=1.8)
    ax.plot(xs, m * xs + b, color=INK, lw=2.5, label="model line")
    ax.scatter(tips.total_bill, tips.tip, s=60, color=BLUE, zorder=3, label="real tips")
    ax.plot([], [], color=RED, lw=1.8, label="residual = real − predicted")
    ax.legend(fontsize=12, frameon=False, loc="upper left")
    ax.set_xlabel("Total bill ($)"); ax.set_ylabel("Tip ($)")
    ax.set_title("Least squares picks the line that makes the sum of (red lines)² as small as possible",
                 fontsize=13)
    return _png(fig)


def r2_visual() -> bytes:
    tips, m, b = _tips_line()
    mean = tips.tip.mean()
    fig, axes = plt.subplots(1, 2, figsize=(15, 4.8), sharey=True)
    for ax, title, pred, col in [(axes[0], "Baseline: always guess the average tip", np.full(len(tips), mean), ORANGE),
                                 (axes[1], "Model: use the bill", m * tips.total_bill + b, BLUE)]:
        for x, y, p in zip(tips.total_bill, tips.tip, pred):
            ax.plot([x, x], [y, p], color=RED, lw=1.6)
        order = np.argsort(tips.total_bill.values)
        ax.plot(tips.total_bill.values[order], np.asarray(pred)[order], color=col, lw=3)
        ax.scatter(tips.total_bill, tips.tip, s=45, color=INK, zorder=3)
        err = ((tips.tip - pred) ** 2).sum()
        ax.set_title(f"{title}\nsum of squared errors = {err:.1f}", fontsize=13)
        ax.set_xlabel("Total bill ($)")
    axes[0].set_ylabel("Tip ($)")
    base = ((tips.tip - mean) ** 2).sum(); mod = ((tips.tip - (m * tips.total_bill + b)) ** 2).sum()
    fig.suptitle(f"R² = 1 − model error / baseline error = 1 − {mod:.1f}/{base:.1f} = {1 - mod / base:.2f}",
                 fontsize=14, weight="bold", y=1.02)
    fig.tight_layout()
    return _png(fig)


def sklearn_api() -> bytes:
    """X matrix + y vector -> fit -> model -> predict."""
    fig, ax = plt.subplots(figsize=(15, 5.2))
    # X matrix
    for i in range(5):
        for j in range(3):
            ax.add_patch(Rectangle((j * 0.8, 3.6 - i * 0.6), 0.8, 0.6, fc=LIGHT_BLUE, ec="white", lw=2))
    ax.text(1.2, 4.45, "X  (features)", ha="center", fontsize=14, weight="bold", color=BLUE)
    ax.text(1.2, 0.75, "2-D table\nshape: (n_samples, n_features)", ha="center", fontsize=11.5, color=MUTED)
    for i in range(5):
        ax.add_patch(Rectangle((2.9, 3.6 - i * 0.6), 0.8, 0.6, fc="#fde3d6", ec="white", lw=2))
    ax.text(3.3, 4.45, "y (target)", ha="center", fontsize=14, weight="bold", color=ORANGE)
    ax.text(3.3, 0.2, "1-D column\nshape: (n_samples,)", ha="center", fontsize=11.5, color=MUTED)
    # 1) fit: X + y -> model
    _arrow(ax, 3.9, 2.6, 5.2, 2.6)
    ax.text(4.55, 2.85, ".fit(X, y)", ha="center", fontsize=13, family="monospace", weight="bold")
    _box(ax, 5.3, 1.8, 3.0, 1.6, "model\n(learned numbers\ninside)", BLUE, "white", size=13)
    ax.text(6.8, 4.0, "model = LinearRegression()", ha="center", fontsize=11.5, family="monospace", color=MUTED)
    # 2) predict: X_new (below) -> model -> predictions
    for i in range(2):
        for j in range(3):
            ax.add_patch(Rectangle((6.05 + j * 0.5, 0.15 - i * 0.35), 0.5, 0.35, fc=PALE, ec="white", lw=1.5))
    ax.text(5.9, 0.0, "X_new\n(never seen)", ha="right", va="center", fontsize=11, color=MUTED)
    _arrow(ax, 6.8, 0.55, 6.8, 1.75)
    _arrow(ax, 8.4, 2.6, 10.6, 2.6)
    ax.text(9.5, 2.85, ".predict(X_new)", ha="center", fontsize=12.5, family="monospace", weight="bold")
    for i in range(2):
        ax.add_patch(Rectangle((10.7, 2.6 - i * 0.6), 0.8, 0.6, fc=AQUA, ec="white", lw=2))
    ax.text(11.1, 3.45, "predictions", ha="center", fontsize=14, weight="bold", color=AQUA)
    ax.text(11.1, 1.35, "one per\nnew row", ha="center", va="top", fontsize=11.5, color=MUTED)
    # 3) score
    _arrow(ax, 11.7, 2.6, 12.9, 2.6)
    ax.text(12.3, 2.85, "score", ha="center", fontsize=13, family="monospace", weight="bold")
    _box(ax, 13.0, 2.05, 2.3, 1.1, "compare with\nthe real answers", PALE, INK, size=12)
    ax.set_xlim(-0.2, 15.5); ax.set_ylim(-0.6, 4.8)
    _off(ax)
    return _png(fig)


def sklearn_map() -> bytes:
    mods = [("sklearn.linear_model", "LinearRegression\nLogisticRegression", "Model", BLUE),
            ("sklearn.neighbors", "KNeighborsClassifier\nKNeighborsRegressor", "Model", BLUE),
            ("sklearn.tree", "DecisionTreeClassifier\nDecisionTreeRegressor", "Model", BLUE),
            ("sklearn.ensemble", "RandomForestClassifier\nGradientBoosting...", "Model", BLUE),
            ("sklearn.cluster", "KMeans\nDBSCAN", "Model (unsupervised)", AQUA),
            ("sklearn.preprocessing", "StandardScaler\nOneHotEncoder", "Prepare data", ORANGE),
            ("sklearn.model_selection", "train_test_split\ncross_val_score", "Split & tune", YELLOW),
            ("sklearn.metrics", "mean_absolute_error\naccuracy_score", "Evaluate", "#6250d6"),
            ("sklearn.pipeline", "make_pipeline", "Chain steps", MUTED)]
    fig, ax = plt.subplots(figsize=(15, 5.6))
    for k, (mod, cls, role, col) in enumerate(mods):
        r, c = divmod(k, 3)
        x, y = c * 5.0, (2 - r) * 1.9
        ax.add_patch(FancyBboxPatch((x, y), 4.7, 1.65, boxstyle="round,pad=0.02,rounding_size=0.1",
                                    fc="white", ec=col, lw=2.5))
        ax.add_patch(Rectangle((x, y + 1.15), 4.7, 0.5, fc=col, ec="none"))
        ink = INK if col == YELLOW else "white"
        ax.text(x + 0.15, y + 1.4, mod, va="center", fontsize=12.5, color=ink, weight="bold", family="monospace")
        ax.text(x + 4.55, y + 1.4, role, va="center", ha="right", fontsize=10.5, color=ink)
        ax.text(x + 0.15, y + 0.57, cls, va="center", fontsize=11.5, color=INK, family="monospace")
    ax.set_xlim(-0.1, 14.8); ax.set_ylim(-0.1, 5.5)
    _off(ax)
    return _png(fig)


def one_hot() -> bytes:
    fig, ax = plt.subplots(figsize=(14, 3.6))

    def table(x0, header, rows, colors):
        cw, rh = 1.35, 0.55
        for j, h in enumerate(header):
            ax.add_patch(Rectangle((x0 + j * cw, 2.4), cw, rh, fc=colors[j], ec="white", lw=2))
            ax.text(x0 + j * cw + cw / 2, 2.4 + rh / 2, h, ha="center", va="center", color="white",
                    fontsize=11.5, weight="bold")
        for i, row in enumerate(rows):
            for j, v in enumerate(row):
                ax.add_patch(Rectangle((x0 + j * cw, 2.4 - (i + 1) * rh), cw, rh, fc="white", ec=PALE, lw=1.5))
                ax.text(x0 + j * cw + cw / 2, 2.4 - (i + 1) * rh + rh / 2, str(v), ha="center", va="center",
                        fontsize=12.5, color=INK, weight="bold" if v == 1 else "normal")

    table(0, ["bill", "day"], [[16.99, "Sun"], [10.34, "Sat"], [21.01, "Thur"], [23.68, "Fri"]], [BLUE, ORANGE])
    _arrow(ax, 3.0, 1.5, 4.3, 1.5)
    ax.text(3.65, 1.75, "get_dummies", ha="center", fontsize=11.5, family="monospace", weight="bold")
    table(4.5, ["bill", "day_Sat", "day_Sun", "day_Thur"],
          [[16.99, 0, 1, 0], [10.34, 1, 0, 0], [21.01, 0, 0, 1], [23.68, 0, 0, 0]], [BLUE, ORANGE, ORANGE, ORANGE])
    ax.text(10.2, 1.9, "Models only understand numbers.\nEach category becomes its own 0/1 column.\n\n"
                       "Fri = all zeros (the dropped 'first' column):\nwith drop_first=True no information is lost.",
            fontsize=12, color=INK, va="center")
    ax.set_xlim(-0.1, 15.0); ax.set_ylim(-0.0, 3.1)
    _off(ax)
    return _png(fig)


def complexity_curve() -> bytes:
    """The classic textbook picture: a wavy pattern + noise, fit with polynomials of rising degree."""
    from numpy.polynomial import Polynomial
    rng = np.random.default_rng(0)
    truth = lambda x: np.sin(2 * np.pi * x)
    degs = list(range(0, 13))
    tr_err, te_err = np.zeros(len(degs)), np.zeros(len(degs))
    reps = 200
    xt = np.linspace(0.02, 0.98, 300)
    for _ in range(reps):
        x = np.sort(rng.uniform(0, 1, 15)); y = truth(x) + rng.normal(0, 0.3, 15)
        yt = truth(xt) + rng.normal(0, 0.3, len(xt))
        for k, d in enumerate(degs):
            p = Polynomial.fit(x, y, d)
            tr_err[k] += np.sqrt(np.mean((p(x) - y) ** 2)) / reps
            te_err[k] += min(np.sqrt(np.mean((p(xt) - yt) ** 2)), 3) / reps
    best = int(np.argmin(te_err))
    fig, ax = plt.subplots(figsize=(11, 4.8))
    ax.axvspan(-0.5, 1.5, color="#eef4fc"); ax.axvspan(best + 4.5, 12.5, color="#fdeee6")
    ax.plot(degs, tr_err, marker="o", lw=2.5, color=BLUE, label="error on TRAINING data")
    ax.plot(degs, te_err, marker="s", lw=2.5, color=ORANGE, label="error on TEST data (new points)")
    top = min(te_err.max(), 1.6) * 1.05
    ax.set_ylim(0, top)
    ax.text(0.5, top * 0.95, "underfit\ntoo simple", ha="center", va="top", fontsize=12, color=BLUE, weight="bold")
    ax.text(11, top * 0.95, "overfit\nmemorizes noise", ha="center", va="top", fontsize=12, color=ORANGE, weight="bold")
    ax.annotate("sweet spot", xy=(best, te_err[best]), xytext=(best + 1.2, te_err[best] + top * 0.25), fontsize=12,
                weight="bold", arrowprops=dict(arrowstyle="-|>", color=INK))
    ax.set_xlabel("model complexity (polynomial degree)"); ax.set_ylabel("typical error")
    ax.legend(frameon=False, fontsize=12, loc="upper center")
    ax.set_xlim(-0.5, 12.5)
    ax.set_title("Training error always falls; test error falls, then rises", fontsize=13.5)
    return _png(fig)


def cross_validation() -> bytes:
    fig, ax = plt.subplots(figsize=(13, 4.2))
    for i in range(5):
        y = 4 - i
        for j in range(5):
            test = i == j
            ax.add_patch(Rectangle((j * 1.6, y), 1.55, 0.7, fc=ORANGE if test else BLUE, ec="white", lw=2))
            ax.text(j * 1.6 + 0.78, y + 0.35, "test" if test else "train", ha="center", va="center",
                    color="white", fontsize=11.5, weight="bold")
        ax.text(-0.2, y + 0.35, f"round {i + 1}", ha="right", va="center", fontsize=12)
        ax.text(8.15, y + 0.35, f"score {[0.81, 0.78, 0.84, 0.80, 0.79][i]:.2f}", va="center", fontsize=12,
                family="monospace")
    ax.text(10.3, 2.6, "Final score =\naverage of 5\n= 0.80 ± 0.02\n\n(example numbers)", va="center", fontsize=14, weight="bold")
    ax.text(4.0, -0.35, "Every row is used for testing exactly once → a more reliable score than one split",
            ha="center", fontsize=12, color=MUTED, style="italic")
    ax.set_xlim(-1.6, 12.8); ax.set_ylim(-0.7, 4.9)
    _off(ax)
    return _png(fig)


# ====================================================================== Session 4

def _mesh(X, step=0.02, pad=0.4):
    x0, x1 = X[:, 0].min() - pad, X[:, 0].max() + pad
    y0, y1 = X[:, 1].min() - pad, X[:, 1].max() + pad
    xx, yy = np.meshgrid(np.arange(x0, x1, step), np.arange(y0, y1, step))
    return xx, yy


def _regions(ax, model, X, y, title):
    from matplotlib.colors import ListedColormap
    names = ["setosa", "versicolor", "virginica"]
    xx, yy = _mesh(X)
    z = model.predict(np.c_[xx.ravel(), yy.ravel()])
    z = np.searchsorted(names, z).reshape(xx.shape)
    ax.contourf(xx, yy, z, levels=[-0.5, 0.5, 1.5, 2.5], cmap=ListedColormap(["#cde2fb", "#fbd9cb", "#c6eedf"]))
    for k, (n, c) in enumerate(zip(names, CLASS3)):
        m = y == n
        ax.scatter(X[m, 0], X[m, 1], s=28, color=c, edgecolor="white", lw=0.7, label=n)
    ax.set_title(title, fontsize=13.5, weight="bold")
    ax.set_xlabel("petal length (cm)")


def knn_boundaries() -> bytes:
    from sklearn.neighbors import KNeighborsClassifier
    iris = _iris()
    X = iris[["petal_length", "petal_width"]].to_numpy(); y = iris.species.to_numpy()
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), sharey=True)
    for ax, k, note in zip(axes, [1, 15, 100], ["jagged: follows every point", "smooth: just right",
                                                "too blurry: one class swallows another"]):
        _regions(ax, KNeighborsClassifier(n_neighbors=k).fit(X, y), X, y, f"k = {k}\n{note}")
    axes[0].set_ylabel("petal width (cm)")
    axes[0].legend(fontsize=10, loc="upper left")
    fig.tight_layout()
    return _png(fig)


def tree_boundaries() -> bytes:
    from sklearn.tree import DecisionTreeClassifier
    iris = _iris()
    X = iris[["petal_length", "petal_width"]].to_numpy(); y = iris.species.to_numpy()
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)
    for ax, d in zip(axes, [2, 12]):
        t = DecisionTreeClassifier(max_depth=d, random_state=0).fit(X, y)
        _regions(ax, t, X, y, f"max_depth = {d}  ({t.get_n_leaves()} boxes)")
    axes[0].set_ylabel("petal width (cm)")
    axes[0].legend(fontsize=10, loc="upper left")
    axes[0].text(0.98, 0.03, "each question cuts along ONE axis\n→ the map is made of rectangles",
                 transform=axes[0].transAxes, ha="right", fontsize=11, color=INK)
    axes[1].text(0.98, 0.03, "a deeper tree adds extra boxes just to\ncatch a few unusual flowers → overfitting risk",
                 transform=axes[1].transAxes, ha="right", fontsize=11, color=INK)
    fig.tight_layout()
    return _png(fig)


def confusion_anatomy() -> bytes:
    fig, ax = plt.subplots(figsize=(14, 5.2))
    cells = [(0, 1, "True Negative", "said 'died', really died", AQUA),
             (1, 1, "False Positive", "said 'survived', really died", RED),
             (0, 0, "False Negative", "said 'died', really survived", RED),
             (1, 0, "True Positive", "said 'survived', really survived", AQUA)]
    for c, r, title, desc, col in cells:
        ax.add_patch(Rectangle((1.5 + c * 3.2, r * 1.8), 3.1, 1.7, fc=col, alpha=0.18, ec=col, lw=2.5))
        ax.text(3.05 + c * 3.2, r * 1.8 + 1.1, title, ha="center", fontsize=14, weight="bold", color=INK)
        ax.text(3.05 + c * 3.2, r * 1.8 + 0.55, desc, ha="center", fontsize=11, color=MUTED)
    ax.text(3.05, 3.75, "predicted: died", ha="center", fontsize=12.5, weight="bold")
    ax.text(6.25, 3.75, "predicted: survived", ha="center", fontsize=12.5, weight="bold")
    ax.text(1.35, 2.65, "actually\ndied", ha="right", va="center", fontsize=12.5, weight="bold")
    ax.text(1.35, 0.85, "actually\nsurvived", ha="right", va="center", fontsize=12.5, weight="bold")
    ax.text(8.3, 3.0, "Accuracy = (TP + TN) / everyone", fontsize=13, weight="bold")
    ax.text(8.3, 2.55, "how often is the model right overall?", fontsize=11.5, color=MUTED)
    ax.text(8.3, 1.85, "Precision = TP / (TP + FP)", fontsize=13, weight="bold")
    ax.text(8.3, 1.4, "when it says 'survived', how often is it right?", fontsize=11.5, color=MUTED)
    ax.text(8.3, 0.7, "Recall = TP / (TP + FN)", fontsize=13, weight="bold")
    ax.text(8.3, 0.25, "of everyone who survived, how many did it find?", fontsize=11.5, color=MUTED)
    ax.set_xlim(-0.2, 14.2); ax.set_ylim(-0.1, 4.1)
    _off(ax)
    return _png(fig)


def scaling_effect() -> bytes:
    rng = np.random.default_rng(2)
    age = rng.uniform(5, 70, 40); fare = rng.gamma(1.5, 25, 40)
    fig, axes = plt.subplots(1, 2, figsize=(15, 4.8))
    ax = axes[0]
    ax.scatter(age, fare, s=35, color=BLUE)
    ax.set_xlim(-10, 520); ax.set_ylim(-10, 520); ax.set_aspect("equal")
    ax.set_xlabel("age (years)"); ax.set_ylabel("fare (£)")
    ax.set_title("Raw: fare spans hundreds, age only ~65\n→ 'distance' is almost all fare", fontsize=13)
    za = (age - age.mean()) / age.std(); zf = (fare - fare.mean()) / fare.std()
    ax = axes[1]
    ax.scatter(za, zf, s=35, color=BLUE)
    ax.set_xlim(-3, 4); ax.set_ylim(-3, 4); ax.set_aspect("equal")
    ax.set_xlabel("age (standardized)"); ax.set_ylabel("fare (standardized)")
    ax.set_title("After StandardScaler: both centered at 0,\nspread 1 → both count equally", fontsize=13)
    fig.tight_layout()
    return _png(fig)


def pipeline_diagram() -> bytes:
    fig, ax = plt.subplots(figsize=(14, 2.8))
    _box(ax, 0, 0.6, 2.6, 1.2, "raw X\n(age, fare, ...)", PALE, INK, size=13)
    _box(ax, 3.4, 0.6, 3.0, 1.2, "StandardScaler\n.fit_transform", ORANGE, "white", size=13)
    _box(ax, 7.2, 0.6, 3.2, 1.2, "KNeighborsClassifier\n.fit / .predict", BLUE, "white", size=13)
    _box(ax, 11.2, 0.6, 2.6, 1.2, "prediction", AQUA, "white", size=13)
    for a, b in [(2.65, 3.35), (6.45, 7.15), (10.45, 11.15)]:
        _arrow(ax, a, 1.2, b, 1.2)
    ax.text(6.9, 0.05, "make_pipeline(StandardScaler(), KNeighborsClassifier())  ←  one object, used like any model",
            ha="center", fontsize=12, family="monospace", color=MUTED)
    ax.set_xlim(-0.1, 13.9); ax.set_ylim(-0.2, 1.9)
    _off(ax)
    return _png(fig)


ALL = {name: fn for name, fn in globals().items()
       if callable(fn) and not name.startswith("_") and fn.__module__ == __name__}
