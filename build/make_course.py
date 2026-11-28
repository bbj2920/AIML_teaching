"""Build every course notebook from the session*.py sources.

    python build/make_course.py            # write notebooks, run them, export HTML slides
    python build/make_course.py --no-run   # only write the notebooks
    python build/make_course.py --decks 2 3 4   # rebuild only these slide decks (labs untouched)

Outputs (project root):
    sessionN_slides.ipynb             RISE slide deck (executed, so outputs show)
    sessionN_lab.ipynb                student exercises (blank, not executed)
    solutions/sessionN_lab_solutions.ipynb
    exports/sessionN_slides.html      reveal.js backup of each deck
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import nbformat
from nbclient import NotebookClient

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

from nb import build_lab, make_notebook, write  # noqa: E402
import explain                                   # noqa: E402
import session1, session2, session3, session4    # noqa: E402

SESSIONS = {1: session1, 2: session2, 3: session3, 4: session4}
LINEAR = {2, 3, 4}      # decks with no vertical sub-slides: left/right arrows only


def flatten(nb):
    """Turn every vertical sub-slide into a normal slide."""
    for cell in nb.cells:
        show = cell.metadata.get("slideshow", {})
        if show.get("slide_type") == "subslide":
            show["slide_type"] = "slide"
    return nb


def run(path: Path, save: bool):
    """Execute with the notebook's own folder as working directory, exactly as Jupyter would."""
    nb = nbformat.read(str(path), as_version=4)
    NotebookClient(nb, timeout=180, kernel_name="python3",
                   resources={"metadata": {"path": str(path.parent)}}).execute()
    if save:
        nbformat.write(nb, str(path))
    return nb


def deck_notebook(n: int):
    mod = SESSIONS[n]
    nb = make_notebook(mod.slides(), slideshow=True, footer=f"Intro to Data Science  ·  {mod.TITLE}")
    if n in LINEAR:
        flatten(nb)
    if n in explain.EXPLAIN:
        explain.insert(nb, n)
    return nb


def run_deck(n: int, path: Path):
    nb = run(path, save=True)
    if n in explain.EXPLAIN:
        nbformat.write(explain.fill(nb, n), str(path))
        nbformat.validate(nbformat.read(str(path), as_version=4))


def export(n: int, footer: str):
    slides = ROOT / f"session{n}_slides.ipynb"
    (ROOT / "exports").mkdir(exist_ok=True)
    subprocess.run([sys.executable, "-m", "nbconvert", "--to", "slides", str(slides),
                    "--output-dir", str(ROOT / "exports"), "--log-level", "ERROR",
                    "--SlidesExporter.reveal_theme=white", "--SlidesExporter.reveal_transition=fade",
                    "--SlidesExporter.reveal_scroll=True", "--SlidesExporter.reveal_number=c/t",
                    "--SlidesExporter.reveal_width=1600", "--SlidesExporter.reveal_height=900"], check=True)
    style_export(ROOT / "exports" / f"session{n}_slides.slides.html", footer)


def main(execute: bool):
    if "--export-only" in sys.argv:      # restyle the HTML decks without rebuilding notebooks
        for n, mod in SESSIONS.items():
            export(n, f"Intro to Data Science  ·  {mod.TITLE}")
        return
    if "--decks" in sys.argv:
        for n in [int(a) for a in sys.argv[sys.argv.index("--decks") + 1:]]:
            slides = ROOT / f"session{n}_slides.ipynb"
            write(deck_notebook(n), slides)
            run_deck(n, slides)
            export(n, f"Intro to Data Science  ·  {SESSIONS[n].TITLE}")
            print(f"session {n}: deck rebuilt")
        return
    for n, mod in SESSIONS.items():
        slides = ROOT / f"session{n}_slides.ipynb"
        lab = ROOT / f"session{n}_lab.ipynb"
        sol = ROOT / "solutions" / f"session{n}_lab_solutions.ipynb"

        footer = f"Intro to Data Science  ·  {mod.TITLE}"
        write(deck_notebook(n), slides)
        write(make_notebook(build_lab(mod.lab(), solutions=False), slideshow=False), lab)
        sol_nb = make_notebook(build_lab(mod.lab(), solutions=True), slideshow=False)
        for cell in sol_nb.cells:      # solutions/ sits one level down from data/
            cell.source = cell.source.replace('"data/', '"../data/')
        write(sol_nb, sol)

        deck = nbformat.read(str(slides), as_version=4)
        n_slides = sum(c.metadata.get("slideshow", {}).get("slide_type") in ("slide", "subslide") for c in deck.cells)
        print(f"session {n}: {n_slides} slides, {len(deck.cells)} cells")

        if not execute:
            continue
        run_deck(n, slides)
        run(sol, save=True)
        run(lab, save=False)          # blanks must not crash
        print(f"           executed OK")
        export(n, footer)


def style_export(html_path: Path, footer: str):
    """Give the static HTML deck the same look as the live RISE slideshow."""
    css = (ROOT / "rise.css").read_text(encoding="utf-8")
    html = html_path.read_text(encoding="utf-8")
    html = html.replace("</head>", f"<style>\n{css}\n</style>\n</head>", 1)
    html = html.replace('<div class="reveal">', f'<div class="ds-footer-fixed">{footer}</div>\n<div class="reveal">', 1)
    html_path.write_text(html, encoding="utf-8")


if __name__ == "__main__":
    main(execute="--no-run" not in sys.argv)
