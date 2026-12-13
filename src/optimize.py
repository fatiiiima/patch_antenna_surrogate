
import json
import os
import time
import warnings

import numpy as np
import pandas as pd
import yaml
from scipy.optimize import differential_evolution

from dataset import load_pool, load_test, get_xy
from fitters import fit_mlp

warnings.filterwarnings("ignore")

# ============================================================
# 0. CONFIGURATION ET CHRONOMETRAGE
# ============================================================

total_start = time.perf_counter()
timings = {}

cfg = yaml.safe_load(open("config.yaml"))
best = json.load(open("results/models/best_params.json"))

names = ["W", "L", "xf"]
B = cfg["bounds_lhs"]

lb = np.array([B[n][0] for n in names])
ub = np.array([B[n][1] for n in names])

F0 = cfg["target"]["f0_ghz"] * 1000.0
S11_LIM = cfg["target"]["s11_max_db"]
S11_MARGIN = S11_LIM - 2.0
TOL = 2.0

# ============================================================
# 1. CHARGEMENT DES DONNEES ET ENTRAINEMENT
# ============================================================

t0 = time.perf_counter()

data = pd.concat(
    [load_pool(), load_test()],
    ignore_index=True
)

models = {}

for target in ["s11_min", "f_res", "bw"]:
    t_model = time.perf_counter()

    models[target] = fit_mlp(
        *get_xy(data, target),
        **best[target]
    )

    timings[f"training_{target}_s"] = (
        time.perf_counter() - t_model
    )

timings["training_total_s"] = time.perf_counter() - t0

print("\n=== ENTRAINEMENT ===")
for k, v in timings.items():
    if k.startswith("training"):
        print(f"{k}: {v:.3f} s")

# ============================================================
# 2. ANALYSE DES DONNEES EXISTANTES
# ============================================================

r = data[data.s11_min < S11_LIM]

near = r[
    (r.f_res * 1000 - F0).abs() < 10
]

print(
    f"\nDonnées avec S11 < {S11_LIM} dB : "
    f"f_res de {r.f_res.min()*1000:.0f} "
    f"à {r.f_res.max()*1000:.0f} MHz"
)

print(
    f"Points à ±10 MHz de la cible et adaptés : {len(near)}"
    + (
        f" | BW max observée : {near.bw.max():.1f} MHz"
        if len(near) else ""
    )
)

# ============================================================
# 3. FONCTION DE PREDICTION
# ============================================================

def predict(X):
    s, ss = models["s11_min"](X, return_std=True)
    f, sf = models["f_res"](X, return_std=True)
    b, sb = models["bw"](X, return_std=True)

    return s, f, b, ss, sf, sb


# ============================================================
# 4. FONCTION OBJECTIF
# ============================================================

def cost(x):
    s, f, b, ss, sf, sb = predict(x.T)

    return (
        -b
        + 10 * np.maximum(0, np.abs(f - F0) - TOL)
        + 5 * np.maximum(0, s - S11_MARGIN)
        + 5 * sf
    )


# ============================================================
# 5. OPTIMISATION DIFFERENTIELLE
# ============================================================

print("\n=== OPTIMISATION DIFFERENTIELLE ===")

t0 = time.perf_counter()

runs = []

for sd in range(8):
    t_seed = time.perf_counter()

    res = differential_evolution(
        cost,
        list(zip(lb, ub)),
        seed=sd,
        popsize=40,
        maxiter=300,
        tol=1e-8,
        vectorized=True,
        updating="deferred",
        polish=False
    )

    seed_time = time.perf_counter() - t_seed

    runs.append((res.fun, res.x))

    print(
        f"Graine {sd} : coût {res.fun:.3f} "
        f"| temps {seed_time:.2f} s"
    )

timings["optimization_8_seeds_s"] = time.perf_counter() - t0

x_opt = min(runs, key=lambda t: t[0])[1]

# ============================================================
# 6. RECHERCHE ALEATOIRE DE CANDIDATS
# ============================================================

print("\n=== RECHERCHE DES CANDIDATS ===")

t0 = time.perf_counter()

rng = np.random.default_rng(cfg["seed"])

Xr = lb + rng.random((200000, 3)) * (ub - lb)

s, f, b, ss, sf, sb = predict(Xr)

ok = (
    (np.abs(f - F0) <= TOL)
    & (s <= S11_MARGIN)
)

print(
    f"Points aléatoires faisables : "
    f"{ok.sum()} sur {len(Xr)}"
)

Xf, bf = Xr[ok], b[ok]

cands = [x_opt]

for i in np.argsort(-bf):
    z = (Xf[i] - lb) / (ub - lb)

    if all(
        np.linalg.norm(
            z - (c - lb) / (ub - lb)
        ) > 0.12
        for c in cands
    ):
        cands.append(Xf[i])

    if len(cands) == 8:
        break

timings["random_search_s"] = time.perf_counter() - t0

# ============================================================
# 7. PREDICTION FINALE ET SAUVEGARDE
# ============================================================

t0 = time.perf_counter()

C = np.round(np.array(cands), 2)

s, f, b, ss, sf, sb = predict(C)

Xtr = data[names].values

d_tr = np.array([
    np.min(
        np.linalg.norm(
            (Xtr - c) / (ub - lb),
            axis=1
        )
    )
    for c in C
])

out = pd.DataFrame(
    dict(
        W=C[:, 0],
        L=C[:, 1],
        xf=C[:, 2],
        pred_s11=s,
        pred_f_MHz=f,
        pred_bw=b,
        std_s11=ss,
        std_f=sf,
        std_bw=sb,
        dist_train=d_tr
    )
)

os.makedirs("results/tables", exist_ok=True)

out.to_csv(
    "results/tables/candidates_rerun.csv",
    index=False
)

timings["final_prediction_and_save_s"] = (
    time.perf_counter() - t0
)

print("\n=== CANDIDATS ===")
print(out.round(3).to_string())

print(
    "\nOptimum aux bornes ?",
    {
        n: (
            "borne"
            if np.isclose(v, lo) or np.isclose(v, hi)
            else "intérieur"
        )
        for n, v, lo, hi in zip(names, x_opt, lb, ub)
    }
)

# ============================================================
# 8. BILAN TEMPOREL
# ============================================================

timings["total_s"] = time.perf_counter() - total_start

timing_df = pd.DataFrame(
    [
        {"phase": k, "time_s": v}
        for k, v in timings.items()
    ]
)

timing_df.to_csv(
    "results/tables/optimization_timing.csv",
    index=False
)

print("\n=== BILAN TEMPOREL ===")

for k, v in timings.items():
    print(f"{k}: {v:.3f} s")

print(
    "\nTemps total : "
    f"{timings['total_s']:.2f} s "
    f"({timings['total_s']/60:.2f} min)"
)

print("\nFichiers enregistrés :")
print("- results/tables/candidates_rerun.csv")
print("- results/tables/optimization_timing.csv")
