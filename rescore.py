"""Recompute metrics from saved results, without loading any model.

python label.py import          # rebuild qrels.jsonl from your existing pool.csv
python rescore.py --run run_4
The previous files are kept as raw_before_rescore.jsonl and metrics_before_rescore.json.
"""
import argparse, shutil
from metrics import score_query
from pipelines.techniques.common.io import (RESULTS, digest, read_json, read_jsonl,
                                            write_json, write_jsonl)
from test import summarise

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", required=True)
    ap.add_argument("--eval", default="data/eval/qrels_tune.jsonl")
    ap.add_argument("--k", nargs="+", type=int, default=[1, 3, 5, 10])
    args = ap.parse_args()
    examples = [e for e in read_jsonl(args.eval) if e["relevant"]]
    eval_id = digest(examples, args.k)
    folders = sorted(p.parent for p in (RESULTS / args.run).glob("*/raw.jsonl"))
    if not folders:
        raise SystemExit(f"No saved results for {args.run}")

    # Check everything before changing anything.
    loaded = {f: {r["id"]: r for r in read_jsonl(f / "raw.jsonl")} for f in folders}
    for folder, raw in loaded.items():
        missing = [e["id"] for e in examples if e["id"] not in raw]
        if missing:
            raise SystemExit(f"{folder.name} has no saved results for {len(missing)} "
                             "questions; use test.py instead.")

    print(f"{'pipeline':20} recall@5 old -> new    MRR old -> new")
    for folder, raw in loaded.items():
        for name in ("raw.jsonl", "metrics.json"):
            stem, ext = name.split(".")
            backup = folder / f"{stem}_before_rescore.{ext}"
            if not backup.exists():
                shutil.copy(folder / name, backup)
        rows = []
        for e in examples:
            r = raw[e["id"]]
            r["metrics"] = score_query(r["retrieved"], e["relevant"], e.get("irrelevant", []),
                                       args.k)
            rows.append(r)
        old = read_json(folder / "metrics_before_rescore.json")
        new = read_json(folder / "metrics.json")
        new.update({k: round(sum(x["metrics"][k] for x in rows) / len(rows), 4)
                    for k in rows[0]["metrics"]})
        new.update(n_queries=len(rows), eval_id=eval_id)
        write_jsonl(folder / "raw.jsonl", rows)
        write_json(folder / "metrics.json", new)
        print(f"{folder.name:20} {old.get('recall@5', 0):.3f} -> {new.get('recall@5', 0):.3f}"
              f"      {old['mrr']:.3f} -> {new['mrr']:.3f}")
    summarise(RESULTS / args.run)

if __name__ == "__main__":
    main()
