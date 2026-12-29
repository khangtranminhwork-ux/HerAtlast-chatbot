"""Try several values of one parameter. Each value becomes its own pipeline in the run.

    python sweep.py build --run run_5 --base dense_rerank --param rerank.candidates --values 15 30 60
    ... label the new passages (the command prints the steps) ...
    python sweep.py score --run run_5 --base dense_rerank --param rerank.candidates --values 15 30 60

--param is STEP.KEY, where STEP is chunker, rerank or a retriever name (bm25, dense, ...).
"""
import argparse, csv, re, subprocess, sys
import run
from create_artifacts import apply_overrides
from pipelines.pipelines import PIPELINES
from pipelines.techniques.common.io import ARTIFACTS, RESULTS, read_json, write_json

COLUMNS = ["recall@5", "hit@5", "mrr", "latency_ms_mean", "judged@5", "n_queries"]

def variant_name(base, param, value):
    step, key = param.split(".")
    short = str(value).rstrip("/").split("/")[-1]  # model names: keep the last part
    return re.sub(r"[^\w.-]+", "-", f"{base}__{step}-{key}-{short}")

def build(args, names):
    path = ARTIFACTS / args.run / "manifest.json"
    manifest = read_json(path)
    if not manifest:
        raise SystemExit(f"No such run: {args.run}")
    specs = {n: apply_overrides(args.base, PIPELINES[args.base], [f"{args.base}.{args.param}={v}"])
             for n, v in zip(names, args.values)}  # fails early on an unknown parameter
    for name, spec in specs.items():
        run.free_models()
        built = run.build(args.run, spec)
        if any(m["built"]["corpus"] != built["corpus"] for m in manifest.values()):
            raise SystemExit("The corpus changed since this run was created. Start a new run.")
        manifest[name] = {"spec": spec, "built": built}
        write_json(path, manifest)
        print(f"[{args.run}] built {name}")
    print(f"""
Next:
  python label.py pool --run {args.run} --limit 150 --pipelines {' '.join(names)}
  python judge.py --confirm-data-sharing
  python label.py import
  python sweep.py score --run {args.run} --base {args.base} --param {args.param} --values {' '.join(args.values)}""")

def score(args, names):
    manifest = read_json(ARTIFACTS / args.run / "manifest.json", {})
    family = ([args.base] if args.base in manifest else []) + names
    missing = [n for n in family if n not in manifest]
    if missing:
        raise SystemExit(f"Not built yet: {missing}")
    subprocess.run([sys.executable, "test.py", "--run", args.run, "--pipelines", *family], check=True)
    rows = [{"pipeline": n, **read_json(RESULTS / args.run / n / "metrics.json")} for n in family]
    out = RESULTS / args.run / f"sweep_{args.base}__{args.param.replace('.', '-')}.csv"
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, ["pipeline", *COLUMNS], extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    width = max(len(n) for n in family)
    print(f"\n{'pipeline':{width}}  " + "  ".join(f"{c:>15}" for c in COLUMNS))
    for r in rows:
        print(f"{r['pipeline']:{width}}  " + "  ".join(f"{r.get(c, ''):>15}" for c in COLUMNS))
    print(f"\nSaved to {out}")
    if any(r["judged@5"] < 1 for r in rows):
        print("WARNING: judged@5 is below 1.0. Pool and judge these variants before comparing.")
    print(f"Only these were re-tested. Before comparing with others: python test.py --run {args.run}")

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("command", choices=["build", "score"])
    ap.add_argument("--run", required=True)
    ap.add_argument("--base", required=True, choices=list(PIPELINES))
    ap.add_argument("--param", required=True, help="STEP.KEY, e.g. chunker.size")
    ap.add_argument("--values", nargs="+", required=True)
    args = ap.parse_args()
    if args.param.count(".") != 1:
        ap.error("--param must look like STEP.KEY")
    names = [variant_name(args.base, args.param, v) for v in args.values]
    if len(set(names)) < len(names):
        raise SystemExit("Two values give the same pipeline name.")
    (build if args.command == "build" else score)(args, names)

if __name__ == "__main__":
    main()
