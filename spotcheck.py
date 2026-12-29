"""Check LLM labels by hand: python spotcheck.py make   then fill check.csv   then  score"""
import csv, random, sys
from label import read_pool
from pipelines.techniques.common.io import DATA

key = lambda r: (r["id"], r["doc"], r["start"], r["end"])
path = DATA / "eval" / "check.csv"
rows = [r for r in read_pool() if r["relevant"].strip() in ("0", "1")]

if sys.argv[1] == "make":
    if path.exists():
        sys.exit("check.csv exists; delete it to start over")
    random.seed(0)
    sample = []
    for label in "01":
        group = [r for r in rows if r["relevant"].strip() == label]
        sample += random.sample(group, min(50, len(group)))
    random.shuffle(sample)
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        w.writerows({**r, "relevant": ""} for r in sample)
else:
    truth = {key(r): r["relevant"].strip() for r in rows}
    with open(path, encoding="utf-8-sig", newline="") as f:
        delimiter = ";" if ";" in f.readline().split("query")[0] else ","
        f.seek(0)
        mine = [r for r in csv.DictReader(f, delimiter=delimiter) if r["relevant"].strip()]
    for label in "01":
        group = [r for r in mine if truth[key(r)] == label]
        same = sum(r["relevant"].strip() == label for r in group)
        print(f"LLM said {label}: you agree on {same}/{len(group)}")


