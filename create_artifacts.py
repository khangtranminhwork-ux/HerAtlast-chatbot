"""python create_artifacts.py --pipelines bm25 dense [--run run_1] [--set dense.model=NAME]"""
import argparse, copy, json, re
import run
from pipelines.pipelines import PIPELINES
from pipelines.techniques.common.io import ARTIFACTS, read_json, write_json

def next_run():
    used = [int(m[1]) for p in ARTIFACTS.glob("run_*") if (m := re.fullmatch(r"run_(\d+)", p.name))]
    return f"run_{max(used, default=0) + 1}"

def apply_overrides(name, spec, overrides):
    """PIPELINE.STEP.KEY=VALUE, where STEP is chunker, rerank or a retriever name."""
    spec = copy.deepcopy(spec)
    for item in overrides:
        path, value = item.split("=", 1)
        pipe, step, key = path.split(".")
        if pipe != name:
            continue
        target = (spec["chunker"][1] if step == "chunker" else
                  spec.get("rerank") if step == "rerank" else spec["retrievers"].get(step))
        if target is None or key not in target:
            raise SystemExit(f"Unknown parameter: {path}")
        try:
            target[key] = json.loads(value)
        except json.JSONDecodeError:
            target[key] = value
    return spec

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pipelines", nargs="+", required=True, choices=list(PIPELINES))
    ap.add_argument("--run", help="existing run to add to; omit for a new one")
    ap.add_argument("--set", nargs="*", default=[], metavar="PIPE.STEP.KEY=VALUE")
    args = ap.parse_args()
    unused = [s for s in args.set if s.split(".")[0] not in args.pipelines]
    if unused:
        raise SystemExit(f"--set refers to pipelines not selected: {unused}")

    name = args.run or next_run()
    path = ARTIFACTS / name / "manifest.json"
    manifest = read_json(path, {})
    for p in args.pipelines:
        spec = apply_overrides(p, PIPELINES[p], args.set)
        run.free_models()
        built = run.build(name, spec)
        if any(m["built"]["corpus"] != built["corpus"] for m in manifest.values()):
            raise SystemExit(f"The corpus changed since {name} was created. Start a new run.")
        manifest[p] = {"spec": spec, "built": built}
        write_json(path, manifest)
        print(f"[{name}] built {p}")

if __name__ == "__main__":
    main()
