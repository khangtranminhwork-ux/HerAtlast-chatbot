"""python test.py --run run_1 [--pipelines bm25] [--eval data/eval/smoke.jsonl]

Re-testing a pipeline overwrites its results; other pipelines in the run are kept.
"""
import argparse, csv, math, statistics
from pathlib import Path
import run
from metrics import score_query
from pipelines.techniques.common.profiling import COMPLEXITY, hardware, timed
from pipelines.techniques.common.io import (ARTIFACTS, RESULTS, corpus_files, corpus_fingerprint, digest, nfc,
                                            read_json, read_jsonl, write_json, write_jsonl)

def p95(values):
    return sorted(values)[math.ceil(.95 * len(values)) - 1]

def profile(name, spec, built):
    steps = [spec["chunker"][0], *spec["retrievers"]]
    steps += ["rrf"] if len(spec["retrievers"]) > 1 else []
    steps += ["cross_encoder"] if spec.get("rerank") else []
    return {s: COMPLEXITY.get(s, "not declared") for s in steps}

def summarise(run_dir):
    rows = [{"pipeline": p.parent.name, **read_json(p)} for p in sorted(run_dir.glob("*/metrics.json"))]
    cols = list(dict.fromkeys(k for r in rows for k in r))
    with open(run_dir / "summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, cols)
        w.writeheader()
        w.writerows(rows)
    if len({r["eval_id"] for r in rows}) > 1:
        print("WARNING: pipelines were scored on different eval sets; re-test them all.")

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", required=True)
    ap.add_argument("--pipelines", nargs="+", help="default: all built in the run")
    ap.add_argument("--eval", default="data/eval/qrels_tune.jsonl")
    ap.add_argument("--k", nargs="+", type=int, default=[1, 3, 5, 10])
    args = ap.parse_args()

    manifest = read_json(ARTIFACTS / args.run / "manifest.json")
    if not manifest:
        raise SystemExit(f"No such run: {args.run}")
    examples = [e for e in read_jsonl(args.eval) if e["relevant"]]
    if not examples:
        raise SystemExit("No labelled queries in the eval file.")
    eval_id = digest(examples, args.k)
    # Tuning results go to results/<run>/; any other eval file gets its own folder.
    stem = Path(args.eval).stem.replace("qrels_", "")
    out_run = args.run if stem in ("tune", "qrels") else f"{args.run}_{stem}"
    docs = {nfc(p.stem).replace("_", " ") for p in corpus_files()}
    missing = sorted({s["doc"] for e in examples for s in e["relevant"]} - docs)
    if missing:
        raise SystemExit(f"Labelled documents not in data/raw/corpus: {missing}\n"
                         f"Corpus has e.g.: {sorted(docs)[:5]}")

    for name in args.pipelines or manifest:
        if name not in manifest:
            raise SystemExit(f"{name} is not built in {args.run}; run create_artifacts.py first.")
        entry = manifest[name]
        if entry["built"]["corpus"] != corpus_fingerprint():
            raise SystemExit("The corpus changed since these artifacts were built. Start a new run.")
        search = None
        run.free_models()
        load_time = {}
        with timed(load_time, "seconds"):
            search = run.load(args.run, entry["spec"], entry["built"])
        search(examples[0]["query"], max(args.k))  # warm-up, not counted
        raw = []
        for e in examples:
            times = {}
            with timed(times, "total"):
                r = search(e["query"], max(args.k), times)
            m = score_query(r, e["relevant"], e.get("irrelevant", []), args.k)
            raw.append({"id": e["id"], "query": e["query"], "metrics": m,
                        "ms": {k: v * 1000 for k, v in times.items()}, "retrieved": r})
        mean = {k: round(sum(x["metrics"][k] for x in raw) / len(raw), 4) for k in raw[0]["metrics"]}
        total = [x["ms"]["total"] for x in raw]
        mean.update(latency_ms_mean=round(statistics.mean(total), 3),
                    latency_ms_p50=round(statistics.median(total), 3),
                    latency_ms_p95=round(p95(total), 3))
        for stage in raw[0]["ms"]:
            if stage != "total":
                mean[f"ms_{stage}"] = round(statistics.mean(x["ms"].get(stage, 0) for x in raw), 3)
        costs = run.build_costs(args.run, entry["built"])
        mean.update(build_s=round(sum(c["seconds"] for c in costs.values()), 3),
                    artifact_mb=round(sum(c["bytes"] for c in costs.values()) / 1e6, 3),
                    n_chunks=costs[entry["built"]["chunks"]]["n_chunks"],
                    load_s=round(load_time["seconds"], 3), n_queries=len(raw), eval_id=eval_id)
        out = RESULTS / out_run / name
        write_jsonl(out / "raw.jsonl", raw)
        write_json(out / "metrics.json", mean)
        write_json(out / "config.json", entry["spec"])
        write_json(out / "cost.json", {
            "build_steps": costs, "query_hardware": hardware(),
            "complexity": profile(name, entry["spec"], entry["built"])})
        print(name, {k: v for k, v in mean.items() if k.startswith(("recall", "mrr", "judged@5", "latency", "build_s"))})
    summarise(RESULTS / out_run)

if __name__ == "__main__":
    main()
