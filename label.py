"""Create ground truth by pooling.

python label.py pool --run run_1 [--limit 30]   -> data/eval/pool.csv (fill 'relevant' with 1 or 0)
python label.py import                          -> data/eval/qrels.jsonl
"""
import argparse, csv
import run
from pipelines.techniques.common.io import ARTIFACTS, DATA, read_json, read_jsonl, write_jsonl

POOL = DATA / "eval" / "pool.csv"
TUNE_QUESTIONS = 150
COLS = ["id", "query", "reference_answer", "doc", "start", "end", "text", "relevant"]

def read_pool():
    if not POOL.exists():
        return []
    with open(POOL, encoding="utf-8-sig", newline="") as f:
        # Excel in some locales saves CSV with ';' instead of ','
        delimiter = ";" if ";" in f.readline().split("query")[0] else ","
        f.seek(0)
        return list(csv.DictReader(f, delimiter=delimiter))

def pool(run_name, limit, depth, start=0, only=None):
    manifest = read_json(ARTIFACTS / run_name / "manifest.json")
    if not manifest:
        raise SystemExit(f"No such run: {run_name}")
    queries = read_jsonl(DATA / "eval" / "queries.jsonl")[start:limit]
    rows = read_pool()  # keep labels already entered
    seen = {(r["id"], r["doc"], int(r["start"]), int(r["end"])) for r in rows}
    missing = [n for n in only or [] if n not in manifest]
    if missing:
        raise SystemExit(f"Not built in {run_name}: {missing}")
    for entry in [manifest[n] for n in only or manifest]:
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

def spans(items):
    """Keep every labelled chunk as it is; metrics.py handles overlaps."""
    return [{"doc": d, "start": a, "end": b} for d, a, b in sorted(set(items))]

def import_labels():
    by_id = {}
    for r in read_pool():
        label = r["relevant"].strip()
        if label not in ("0", "1"):
            continue
        e = by_id.setdefault(r["id"], {"id": r["id"], "query": r["query"], "1": [], "0": []})
        e[label].append((r["doc"], int(r["start"]), int(r["end"])))
    out = [{"id": e["id"], "query": e["query"], "relevant": spans(e["1"]),
            "irrelevant": spans(e["0"])} for e in by_id.values()]
    write_jsonl(DATA / "eval" / "qrels.jsonl", out)
    # The first TUNE_QUESTIONS are for improving pipelines; the rest are the final test.
    order = [q["id"] for q in read_jsonl(DATA / "eval" / "queries.jsonl")]
    tune = set(order[:TUNE_QUESTIONS])
    for name, part in (("tune", [e for e in out if e["id"] in tune]),
                       ("test", [e for e in out if e["id"] not in tune])):
        write_jsonl(DATA / "eval" / f"qrels_{name}.jsonl", part)
        print(f"  {name}: {sum(bool(e['relevant']) for e in part)} answerable of {len(part)}")
    print(f"{len(out)} queries labelled, {sum(not e['relevant'] for e in out)} with no answer in pool")

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("command", choices=["pool", "import"])
    ap.add_argument("--run")
    ap.add_argument("--limit", type=int, help="stop before this question number")
    ap.add_argument("--start", type=int, default=0, help="skip this many questions")
    ap.add_argument("--depth", type=int, default=5)
    ap.add_argument("--pipelines", nargs="+", help="pool only these; default: all in the run")
    a = ap.parse_args()
    if a.command == "import":
        import_labels()
    elif not a.run:
        ap.error("pool needs --run")
    else:
        pool(a.run, a.limit, a.depth, a.start, a.pipelines)
