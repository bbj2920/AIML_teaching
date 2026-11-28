"""Download the four classic teaching datasets once, so class works offline.

Run from the project root:  python build/fetch_data.py
"""
from pathlib import Path
from urllib.request import urlopen

BASE = "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/"
DATASETS = ["penguins", "titanic", "tips", "iris"]

out = Path(__file__).resolve().parent.parent / "data"
out.mkdir(exist_ok=True)

for name in DATASETS:
    target = out / f"{name}.csv"
    if target.exists():
        print(f"exists   {target.name}")
        continue
    with urlopen(BASE + f"{name}.csv", timeout=30) as resp:
        target.write_bytes(resp.read())
    print(f"saved    {target.name}  ({target.stat().st_size:,} bytes)")
