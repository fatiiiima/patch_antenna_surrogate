import os, pandas as pd, matplotlib.pyplot as plt
os.makedirs("results/figures", exist_ok=True)
T = {"s11_min": "S11 min (dB)", "f_res": "f_res (MHz)", "bw": "Bande passante (MHz)"}

fig, ax = plt.subplots(1, 3, figsize=(14, 4.2))
for a, (t, lab) in zip(ax, T.items()):
    d = pd.read_csv(f"results/tables/test_predictions_{t}.csv")
    a.scatter(d.y_true, d.y_MLP, s=18, label=f"MLP (n={len(d)})")
    a.scatter(d.y_true, d.y_GPR, s=22, marker="x", label=f"GPR (n={len(d)})")
    lo, hi = d.y_true.min(), d.y_true.max()
    a.plot([lo, hi], [lo, hi], "k--", lw=1)
    a.set(xlabel=f"{lab} simulé (CST)", ylabel="prédit", title=t); a.legend()
plt.tight_layout(); plt.savefig("results/figures/parity.png", dpi=200); plt.close()

fig, ax = plt.subplots(1, 3, figsize=(14, 3.8))
for a, (t, lab) in zip(ax, T.items()):
    d = pd.read_csv(f"results/tables/test_predictions_{t}.csv")
    a.hist(d.y_MLP - d.y_true, bins=15, alpha=0.7, label="MLP")
    a.hist(d.y_GPR - d.y_true, bins=15, alpha=0.5, label="GPR")
    a.axvline(0, color="k", lw=1); a.set(xlabel=f"erreur de prédiction ({lab})", title=t); a.legend()
plt.tight_layout(); plt.savefig("results/figures/residuals.png", dpi=200); plt.close()

lc = pd.read_csv("results/tables/learning_curve.csv")
fig, ax = plt.subplots(1, 3, figsize=(14, 3.8))
for a, t in zip(ax, T):
    for m, g in lc[lc.target == t].groupby("model"):
        s = g.groupby("n").MAE.agg(["mean", "std"])
        a.errorbar(s.index, s["mean"], yerr=s["std"], marker="o", capsize=3, label=m)
    a.set(xlabel="nombre de points d'entraînement", ylabel="MAE (validation)", title=t, yscale="log"); a.legend()
plt.tight_layout(); plt.savefig("results/figures/learning_curve.png", dpi=200)
print("figures enregistrées dans results/figures")