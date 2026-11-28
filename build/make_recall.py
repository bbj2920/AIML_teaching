"""Build the animated code-recall decks:  python build/make_recall.py

Runs every card of recall_cards.py for real, then writes one self-contained HTML file per session:
    exports/sessionN_code_recall.html      (no internet or Python needed to present)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from nbclient import NotebookClient
from nbformat.v4 import new_code_cell, new_notebook
from pygments.lexers import PythonLexer
from pygments.token import Token

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from nb import SETUP, _clean          # noqa: E402
from recall_cards import DECKS        # noqa: E402

PRELUDE = _clean(SETUP) + """
%config InlineBackend.figure_format = "retina"
plt.rcParams["figure.figsize"] = (7.6, 5.6)
sns.set_context("talk", font_scale=0.95)
"""


def css_class(tok) -> str:
    for parent, name in [(Token.Comment, "c"), (Token.Literal.String, "s"), (Token.Literal.Number, "n"),
                         (Token.Keyword, "k"), (Token.Operator.Word, "k"), (Token.Operator, "o"),
                         (Token.Name.Builtin, "b"), (Token.Name.Namespace, "m")]:
        if tok in parent:
            return name
    return ""


def runs(marked: str) -> tuple[str, list]:
    """'a ⟦b⟧' -> plain code and runs of [css class, text, is_blank]."""
    plain, blank, inside = [], [], False
    for ch in marked:
        if ch in "⟦⟧":
            inside = ch == "⟦"
        else:
            plain.append(ch)
            blank.append(inside)
    src = "".join(plain)
    cls = []
    for tok, text in PythonLexer(stripnl=False, ensurenl=False).get_tokens(src):
        cls += [css_class(tok)] * len(text)
    assert len(cls) == len(src), src
    out = []
    for ch, k, b in zip(src, cls, blank):
        if out and out[-1][0] == k and out[-1][2] == b:
            out[-1][1] += ch
        else:
            out.append([k, ch, b])
    return src, out


def output(cell) -> dict:
    """Collect text, HTML table and image output of one executed cell."""
    res = {"text": "", "html": "", "img": ""}
    for o in cell.outputs:
        if o.output_type == "stream":
            if o.name == "stdout":
                res["text"] += o.text
            else:
                print("   stderr:", o.text.strip()[:300])
            continue
        data = o.get("data", {})
        if "image/png" in data:
            res["img"] = "data:image/png;base64," + data["image/png"].replace("\n", "")
        elif "text/html" in data and 'class="dataframe"' in data["text/html"]:
            res["html"] = data["text/html"][data["text/html"].index("<table"):].replace("</div>", "")
        elif "text/plain" in data:
            res["text"] += data["text/plain"]
    return res


def build(n: int):
    title, dataset, cards = DECKS[n]
    parsed, cells = [], [new_code_cell(PRELUDE)]
    for c in cards:
        chunks = [(runs(code), why) for code, why in c["chunks"]]
        cells.append(new_code_cell("\n".join(src for (src, _), _ in chunks)))
        parsed.append(chunks)
    nb = new_notebook(cells=cells)
    NotebookClient(nb, timeout=180, kernel_name="python3", resources={"metadata": {"path": str(ROOT)}}).execute()

    data = {"session": n, "title": title, "dataset": dataset, "cards": []}
    for c, chunks, cell in zip(cards, parsed, nb.cells[1:]):
        out = output(cell)
        print(f"--- S{n} {c['topic']}: {c['take']}\n{out['text'][:700]}{'[table]' if out['html'] else ''}"
              f"{'[image]' if out['img'] else ''}")
        data["cards"].append({"topic": c["topic"], "ask": c["ask"], "take": c["take"], "out": out,
                              "chunks": [{"runs": r, "why": why} for (_, r), why in chunks]})
    page = (HERE / "recall_template.html").read_text(encoding="utf-8")
    payload = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
    page = page.replace("__TITLE__", f"Session {n} Code Recall").replace("__DATA__", payload)
    path = ROOT / "exports" / f"session{n}_code_recall.html"
    path.write_text(page, encoding="utf-8")
    print(f"=== wrote {path.name}: {len(cards)} cards")


if __name__ == "__main__":
    for session in [int(a) for a in sys.argv[1:]] or DECKS:   # e.g. make_recall.py 1
        build(session)
