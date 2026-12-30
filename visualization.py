"""python visualization.py --run run_1 [--metric recall@5]"""
import argparse, csv
import matplotlib
import numpy as  np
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

rows_comp = sorted(rows, key=lambda r: float(r["recall@5"]))
y = np.arange(len(rows_comp))
h = 0.38

fig, ax = plt.subplots(figsize=(8, 1 + 0.35 * len(rows_comp)))
ax.barh(y + h / 2, [float(r["hit@5"]) for r in rows_comp], height=h, label="hit@5", color="#b4c6dc")
ax.barh(y - h / 2, [float(r["recall@5"]) for r in rows_comp], height=h, label="recall@5", color="#1f4d78")

ax.set_yticks(y)
ax.set_yticklabels([r["pipeline"] for r in rows_comp])
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.legend(loc="lower right", frameon=False)

plt.tight_layout()
out_comp = FIGURES / a.run / "hit_vs_recall.png"
plt.savefig(out_comp, dpi=150)
print(out_comp)

#  python visualization.py --run run_N