"""python diagnose.py --run run_5 --a dense --b dense_structured   (no models needed)

Separates a real retrieval difference from a labelling difference.
"""
import argparse
from metrics import matches, score_query
from pipelines.techniques.common.io import RESULTS, read_jsonl

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--run", required=True)
ap.add_argument("--a", default="dense")
ap.add_argument("--b", default="dense_structured")
args = ap.parse_args()
gold = {e["id"]: e for e in read_jsonl("data/eval/qrels_tune.jsonl") if e["relevant"]}

for name in (args.a, args.b):
    raw = [r for r in read_jsonl(RESULTS / args.run / name / "raw.jsonl") if r["id"] in gold]
    strict = loose = right_doc = 0
    conflicts = []
    for r in raw:
        e, top = gold[r["id"]], r["retrieved"][:5]
        strict += score_query(top, e["relevant"], e["irrelevant"], [5])["recall@5"]
        loose += score_query(top, e["relevant"], [], [5])["recall@5"]
        right_doc += any(c["doc"] == s["doc"] for c in top for s in e["relevant"])
        labelled_0 = {(s["doc"], s["start"], s["end"]) for s in e["irrelevant"]}
        conflicts += [(r["query"], c) for c in top
                      if (c["doc"], c["start"], c["end"]) in labelled_0
                      and any(matches(c, s) for s in e["relevant"])]
    n = len(raw)
    print(f"\n{name} ({n} questions)")
    print(f"  right document in top 5:            {right_doc / n:.3f}")
    print(f"  recall@5 as scored:                 {strict / n:.3f}")
    print(f"  recall@5 ignoring own '0' labels:   {loose / n:.3f}")
    print(f"  chunks labelled 0 that largely overlap a chunk labelled 1: {len(conflicts)}")
    for query, c in conflicts[:3]:
        print(f"\n    Q: {query[:200]}\n    labelled 0: {c['text'][:400]}")
