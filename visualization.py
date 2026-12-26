"""python visualization.py --run run_1 [--metric recall@5]"""
import argparse, csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pipelines.techniques.common.io import FIGURES, RESULTS

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--run", required=True)
ap.add_argument("--metric", default="recall@5")
a = ap.parse_args()
with open(RESULTS / a.run / "summary.csv", encoding="utf-8") as f:
    rows = sorted(csv.DictReader(f), key=lambda r: float(r[a.metric]))
plt.figure(figsize=(8, 1 + .5 * len(rows)))
plt.barh([r["pipeline"] for r in rows], [float(r[a.metric]) for r in rows])
plt.xlabel(a.metric)
plt.title(a.run)
plt.tight_layout()
(FIGURES / a.run).mkdir(parents=True, exist_ok=True)
out = FIGURES / a.run / f"{a.metric.replace('@', '_at_')}.png"
plt.savefig(out, dpi=150)
print(out)
