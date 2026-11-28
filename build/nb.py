"""Small DSL for writing RISE slide notebooks and lab notebooks.

Every helper returns a list of nbformat cells so session files can simply
concatenate lists. Slide types follow RISE / nbconvert:
  slide | subslide | fragment | - (continue on same slide) | skip | notes
"""
from __future__ import annotations

import base64
from dataclasses import dataclass
from textwrap import dedent

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook


# Shared code blocks end with SEP so they can be glued to an indented snippet:
# each piece is dedented on its own.
SEP = "\x00"


def _clean(text: str) -> str:
    return "\n".join(dedent(p).strip("\n") for p in text.split(SEP) if p.strip())


def _md(text: str, kind: str, attachments: dict | None = None):
    cell = new_markdown_cell(_clean(text))
    cell.metadata["slideshow"] = {"slide_type": kind}
    if attachments:
        cell["attachments"] = attachments
    return cell


def slide(text: str, notes: str | None = None) -> list:
    """A new horizontal slide (markdown), with optional speaker notes."""
    cells = [_md(text, "slide")]
    if notes:
        cells.append(_md(notes, "notes"))
    return cells


def sub(text: str, notes: str | None = None) -> list:
    """A new vertical sub-slide (markdown)."""
    cells = [_md(text, "subslide")]
    if notes:
        cells.append(_md(notes, "notes"))
    return cells


def frag(text: str) -> list:
    """Markdown that appears on the current slide on the next click."""
    return [_md(text, "fragment")]


def more(text: str) -> list:
    """Markdown that continues the current slide (no click)."""
    return [_md(text, "-")]


def note(text: str) -> list:
    return [_md(text, "notes")]


def code(src: str, kind: str = "-", notes: str | None = None) -> list:
    """A code cell. Default: shown on the current slide."""
    cell = new_code_cell(_clean(src))
    cell.metadata["slideshow"] = {"slide_type": kind}
    return [cell] + (note(notes) if notes else [])


def code_slide(title: str, src: str, notes: str | None = None, kind: str = "subslide") -> list:
    """Title + code on a fresh (sub)slide: the most common live-coding pattern."""
    cells = [_md(title, kind)] + code(src)
    if notes:
        cells += note(notes)
    return cells


def title_slide(session: int, title: str, subtitle: str, agenda: list[str], notes: str | None = None) -> list:
    """Styled opening slide (classes defined in rise.css)."""
    items = "".join(f"<li>{a}</li>" for a in agenda)
    html = (f'<div class="ds-title">\n<div class="ds-kicker">Intro to Data Science · Session {session}</div>\n\n'
            f"# {title}\n\n"
            f'<div class="ds-subtitle">{subtitle}</div>\n'
            f'<ol class="ds-agenda">{items}</ol>\n</div>')
    return slide(html, notes)


def section(kicker: str, title: str, text: str = "", notes: str | None = None) -> list:
    """Section divider slide."""
    html = (f'<div class="ds-section">\n<div class="ds-kicker">{kicker}</div>\n\n# {title}\n\n'
            f"{_clean(text)}\n\n</div>")
    return slide(html, notes)


def two_col(left_md: str, name: str, png: bytes, kind: str = "subslide", notes: str | None = None,
            wide_left: bool = False) -> list:
    """Markdown on the left, an embedded figure on the right."""
    cls = ' class="ds-wide"' if wide_left else ""
    body = (f'<div class="ds-cols">\n<div{cls}>\n\n{_clean(left_md)}\n\n</div>\n<div>\n\n'
            f"![{name}](attachment:{name}.png)\n\n</div>\n</div>")
    att = {f"{name}.png": {"image/png": base64.b64encode(png).decode()}}
    cells = [_md(body, kind, att)]
    if notes:
        cells += note(notes)
    return cells


def image_slide(text_before: str, name: str, png: bytes, text_after: str = "",
                kind: str = "slide", notes: str | None = None) -> list:
    """Markdown slide with an embedded PNG (stored as a cell attachment)."""
    body = _clean(text_before) + f"\n\n![{name}](attachment:{name}.png)\n\n" + _clean(text_after)
    att = {f"{name}.png": {"image/png": base64.b64encode(png).decode()}}
    cells = [_md(body, kind, att)]
    if notes:
        cells += note(notes)
    return cells


# ---------------------------------------------------------------- labs

@dataclass
class Task:
    """One lab exercise. The student copy gets a blank cell; solutions get `solution`."""
    prompt: str
    solution: str
    answer_is_text: bool = False   # True -> blank markdown cell for a written answer


def build_lab(items: list, solutions: bool):
    cells = []
    n = 0
    for item in items:
        if isinstance(item, Task):
            n += 1
            cells.append(new_markdown_cell(f"### Task {n}\n" + _clean(item.prompt)))
            if item.answer_is_text:
                text = _clean(item.solution) if solutions else "*Your answer here...*"
                cells.append(new_markdown_cell(("**Sample answer:** " if solutions else "") + text))
            else:
                src = _clean(item.solution) if solutions else "# YOUR CODE HERE\n"
                cells.append(new_code_cell(src))
        else:
            cells.extend(item)
    return cells


# ---------------------------------------------------------------- notebooks

KERNEL = {"display_name": "Python 3", "language": "python", "name": "python3"}

RISE = {
    "scroll": True,            # long code output stays reachable
    "theme": "white",
    "transition": "fade",
    "width": "100%",
    "height": "100%",
    "center": False,           # top-aligned slides
    "slideNumber": "c/t",
    "start_slideshow_at": "beginning",
    "enable_chalkboard": True,
}


def make_notebook(cells: list, slideshow: bool, footer: str | None = None):
    nb = new_notebook(cells=cells)
    nb.metadata["kernelspec"] = KERNEL
    nb.metadata["language_info"] = {"name": "python"}
    if slideshow:
        nb.metadata["rise"] = dict(RISE, **({"footer": footer} if footer else {}))
    else:  # labs are plain notebooks: drop slide metadata
        for c in nb.cells:
            c.metadata.pop("slideshow", None)
    return nb


def write(nb, path):
    nbformat.validate(nb)
    path.parent.mkdir(parents=True, exist_ok=True)
    nbformat.write(nb, str(path))


# ---------------------------------------------------------------- shared code

SETUP = '''
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Course chart style: big fonts for slides, one fixed color order for categories
PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
sns.set_theme(style="whitegrid", context="talk", palette=PALETTE)
plt.rcParams["figure.figsize"] = (9, 4.8)
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False
''' + SEP
