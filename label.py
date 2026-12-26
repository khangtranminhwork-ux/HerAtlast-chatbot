"""Create ground truth by pooling.

python label.py pool --run run_1 [--limit 30]   -> data/eval/pool.csv (fill 'relevant' with 1 or 0)
python label.py import                          -> data/eval/qrels.jsonl
"""
import argparse, csv
import run
from pipelines.techniques.common.io import ARTIFACTS, DATA, read_json, read_jsonl, write_jsonl

POOL = DATA / "eval" / "pool.csv"
COLS = ["id", "query", "reference_answer", "doc", "start", "end", "text", "relevant"]

def read_pool():
    if not POOL.exists():
        return []
    with open(POOL, encoding="utf-8-sig", newline="") as f:
        # Excel in some locales saves CSV with ';' instead of ','
        delimiter = ";" if ";" in f.readline().split("query")[0] else ","
        f.seek(0)
        return list(csv.DictReader(f, delimiter=delimiter))

def pool(run_name, limit, depth):
    manifest = read_json(ARTIFACTS / run_name / "manifest.json")
    if not manifest:
        raise SystemExit(f"No such run: {run_name}")
    queries = read_jsonl(DATA / "eval" / "queries.jsonl")[:limit]
    rows = read_pool()  # keep labels already entered
    seen = {(r["id"], r["doc"], int(r["start"]), int(r["end"])) for r in rows}
    for entry in manifest.values():
        run.free_models()
        ranked = run.retrieve(run_name, entry["spec"], entry["built"],
                              [q["query"] for q in queries], depth)
        for q, chunks in zip(queries, ranked):
            for c in chunks:
                key = (q["id"], c["doc"], c["start"], c["end"])
                if key not in seen:
                    seen.add(key)
                    rows.append({**{k: q[k] for k in COLS[:3]},
                                 **{k: c[k] for k in ("doc", "start", "end", "text")}, "relevant": ""})
    rows.sort(key=lambda r: (r["id"], r["doc"], int(r["start"])))
    with open(POOL, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, COLS)
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} rows in {POOL}")

def merge(spans):
    out = []
    for doc, a, b in sorted(spans):
        if out and out[-1]["doc"] == doc and a < out[-1]["end"]:
            out[-1]["end"] = max(out[-1]["end"], b)
        else:
            out.append({"doc": doc, "start": a, "end": b})
    return out

def import_labels():
    by_id = {}
    for r in read_pool():
        label = r["relevant"].strip()
        if label not in ("0", "1"):
            continue
        e = by_id.setdefault(r["id"], {"id": r["id"], "query": r["query"], "1": [], "0": []})
        e[label].append((r["doc"], int(r["start"]), int(r["end"])))
    out = [{"id": e["id"], "query": e["query"], "relevant": merge(e["1"]),
            "irrelevant": merge(e["0"])} for e in by_id.values()]
    write_jsonl(DATA / "eval" / "qrels.jsonl", out)
    print(f"{len(out)} queries labelled, {sum(not e['relevant'] for e in out)} with no answer in pool")

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("command", choices=["pool", "import"])
    ap.add_argument("--run")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--depth", type=int, default=5)
    a = ap.parse_args()
    if a.command == "import":
        import_labels()
    elif not a.run:
        ap.error("pool needs --run")
    else:
        pool(a.run, a.limit, a.depth)
