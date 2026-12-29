import csv, json, random
from label import read_pool
from pipelines.techniques.common.io import DATA

def top5(name):
    with open(f"results/run_5/{name}/raw.jsonl", encoding="utf-8") as f:
        return {(r["id"], c["doc"], str(c["start"]), str(c["end"]))
                for r in map(json.loads, f) for c in r["retrieved"][:5]}

only = top5("bm25_section") - top5("dense")
rows = [r for r in read_pool() if (r["id"], r["doc"], r["start"], r["end"]) in only]
random.seed(1)
sample = []
for label in "01":
    group = [r for r in rows if r["relevant"].strip() == label]
    print(f"labelled {label}: {len(group)} of {len(rows)}")
    sample += random.sample(group, min(30, len(group)))
random.shuffle(sample)
with open(DATA / "eval" / "check.csv", "w", encoding="utf-8-sig", newline="") as f:
    w = csv.DictWriter(f, rows[0].keys())
    w.writeheader()
    w.writerows({**r, "relevant": ""} for r in sample)