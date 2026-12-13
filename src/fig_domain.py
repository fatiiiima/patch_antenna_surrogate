
import pandas as pd, matplotlib.pyplot as plt
from dataset import load_pool, load_test
d = pd.concat([load_pool(), load_test()]); c = pd.read_csv("results/tables/candidates.csv")
r = d[d.resonance_found]
fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
for a, (x, y) in zip(ax, [("L", "xf"), ("W", "xf")]):
    sc = a.scatter(r[x], r[y], c=r.f_res * 1000, s=22, cmap="viridis")
    a.scatter(d[~d.resonance_found][x], d[~d.resonance_found][y], c="lightgray", s=12, label="non adapté")
    a.scatter(c[x], c[y], marker="*", s=180, c="red", edgecolor="k", label="candidats")
    a.set(xlabel=x + " (mm)", ylabel=y + " (mm)"); a.legend()
fig.colorbar(sc, ax=ax, label="f_res CST (MHz)")
plt.savefig("results/figures/domain_vs_candidates.png", dpi=200, bbox_inches="tight")