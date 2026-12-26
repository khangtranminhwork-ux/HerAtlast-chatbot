"""python compare.py run_4 PIPELINE_A PIPELINE_B recall@5   (paired bootstrap)"""
import json, random, sys

run, a, b, metric = sys.argv[1:5]

def load(name):
    with open(f"results/{run}/{name}/raw.jsonl", encoding="utf-8") as f:
        return {r["id"]: r["metrics"][metric] for r in map(json.loads, f)}

x, y = load(a), load(b)
if x.keys() != y.keys():
    sys.exit("The two were scored on different questions; re-test both.")
diff = [x[i] - y[i] for i in x]
random.seed(0)
means = sorted(sum(random.choices(diff, k=len(diff))) / len(diff) for _ in range(10000))
print(f"{a} - {b} on {metric}: {sum(diff) / len(diff):+.3f}, "
      f"95% interval [{means[249]:+.3f}, {means[9749]:+.3f}]")
