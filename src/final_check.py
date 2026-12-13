import glob, numpy as np, pandas as pd, yaml
import matplotlib.pyplot as plt
from cst_io import read_curve

cfg = yaml.safe_load(open("config.yaml"))
F0, LIM = cfg["target"]["f0_ghz"], cfg["target"]["s11_max_db"]
ver = pd.read_csv("results/tables/verification.csv")
files = sorted(glob.glob("data/raw/cst/verify/verify_*.txt"))

def band_around(f, s, f_ref, thr=-10.0):
    i = int(np.argmin(np.abs(f - f_ref)))
    if s[i] >= thr:
        return np.nan, np.nan
    lo = i
    while lo > 0 and s[lo - 1] < thr: lo -= 1
    hi = i
    while hi < len(f) - 1 and s[hi + 1] < thr: hi += 1
    if lo == 0 or hi == len(f) - 1:
        return np.nan, np.nan
    cross = lambda a, b: f[a] + (thr - s[a]) * (f[b] - f[a]) / (s[b] - s[a])
    return cross(lo - 1, lo), cross(hi, hi + 1)

rows, curves = [], []
for p in files[:len(ver)]:
    f, s, _ = read_curve(p)
    lo, hi = band_around(f, s, F0)
    rows.append(dict(s11_245=float(np.interp(F0, f, s)), band_low=lo * 1000,
                     band_high=hi * 1000, bw_245=(hi - lo) * 1000))
    curves.append((f, s))
m = ver.join(pd.DataFrame(rows))
m.insert(0, "n", range(1, len(m) + 1))
m["marge_dB"] = LIM - m.s11_245                      # > 0 : critère respecté
m["ok_245"] = m.s11_245 < LIM
cols = ["n", "W", "L", "xf", "cst_f_MHz", "cst_s11", "s11_245", "marge_dB", "bw_245", "ok_245"]
pd.set_option("display.width", 200)
print(m[cols].round(2).to_string())
good = m[m.ok_245].sort_values("bw_245", ascending=False)
print("\nGéométries qui respectent S11(2,45 GHz) < %g dB, classées par bande passante :" % LIM)
print(good[cols].round(2).to_string() if len(good) else "aucune")
m.to_csv("results/tables/verification_245.csv", index=False)

fig, axs = plt.subplots(2, 4, figsize=(16, 7), sharey=True)
for i, (a, (f, s), (_, r)) in enumerate(zip(axs.ravel(), curves, m.iterrows()), start=1):
    a.plot(f, s, lw=1.5, label="CST")
    a.plot(r.pred_f_MHz / 1000, r.pred_s11, "r*", ms=11, label="prédit (surrogate)")
    a.axvline(F0, color="k", ls=":"); a.axhline(-10, color="gray", ls="--", lw=.8)
    a.axhline(LIM, color="g", ls="--", lw=.8)
    a.set(xlim=(2.2, 2.7), title=f"#{i} W={r.W}, L={r.L}, xf={r.xf}", xlabel="f (GHz)")
axs[0, 0].set_ylabel("S11 (dB)"); axs[1, 0].set_ylabel("S11 (dB)"); axs[0, 0].legend()
plt.tight_layout(); plt.savefig("results/figures/candidates_cst_vs_pred.png", dpi=200)