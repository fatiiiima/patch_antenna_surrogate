# src/timing_summary.py
import pandas as pd

# ------------------------------------------------------------------
# 1. Durées mesurées (somme des run_time de CST, en secondes)
# ------------------------------------------------------------------
N_GRID, N_LHS, N_TEST = 125, 200, 50
T_GRID, T_LHS, T_TEST = 1599, 3456, 668
N_SIM = N_GRID + N_LHS + N_TEST                       # 375
T_CST_MESURE = T_GRID + T_LHS + T_TEST                # 5723 s
T_MOY = T_CST_MESURE / N_SIM                          # 15,26 s

# Durées python mesurées (optimization_timing.csv)
t = pd.read_csv("results/tables/optimization_timing.csv").set_index("phase").time_s
T_TRAIN = t["training_total_s"]
T_OPT = t["optimization_8_seeds_s"] + t["random_search_s"]

# ------------------------------------------------------------------
# 2. Valeurs estimées (à signaler comme telles)
# ------------------------------------------------------------------
N_VERIF = 8
T_VERIF = T_MOY            # 8 vérifications manuelles, non chronométrées
T_TUNE = 20 * 60           # réglage Optuna, non chronométré
K_VERIF = 3                # simulations CST de vérification par nouvelle cible

# ------------------------------------------------------------------
# 3. Calculs
# ------------------------------------------------------------------
sims_s = T_CST_MESURE + N_VERIF * T_VERIF
build = sims_s + T_TUNE + T_TRAIN
per_opt = T_OPT + K_VERIF * T_VERIF
per_point_us = t["random_search_s"] / 200000 * 1e6    # borne haute (inclut la sélection)

print("=== Durées CST mesurées ===")
print(f"Grille : {N_GRID} runs, {T_GRID/60:.2f} min, {T_GRID/N_GRID:.2f} s/run")
print(f"LHS    : {N_LHS} runs, {T_LHS/60:.2f} min, {T_LHS/N_LHS:.2f} s/run")
print(f"Test   : {N_TEST} runs, {T_TEST/60:.2f} min, {T_TEST/N_TEST:.2f} s/run")
print(f"Total  : {N_SIM} runs, {T_CST_MESURE/60:.2f} min ({T_CST_MESURE/3600:.2f} h), {T_MOY:.2f} s/run")

print("\n=== Construction du surrogate ===")
print(f"Simulations CST : {sims_s/3600:.2f} h (dont {T_CST_MESURE/3600:.2f} h mesurées, "
      f"{N_VERIF} vérifications estimées à {T_VERIF:.1f} s)")
print(f"Réglage Optuna (estimé) : {T_TUNE/60:.0f} min")
print(f"Entraînement final des 3 MLP (mesuré) : {T_TRAIN:.0f} s")
print(f"TOTAL : {build/3600:.2f} h")

print("\n=== Exploitation ===")
print(f"Inférence : <= {per_point_us:.0f} µs par point | gain par évaluation >= {T_MOY/(per_point_us*1e-6):.1e}")
print(f"200 000 géométries : CST {200000*T_GRID/N_GRID/86400:.1f} à {200000*T_LHS/N_LHS/86400:.1f} jours "
      f"({200000*T_MOY/86400:.1f} j à {T_MOY:.1f} s/run) | surrogate {t['random_search_s']:.1f} s")
print(f"Nouvelle cible sans réentraînement : {per_opt:.0f} s "
      f"({T_OPT:.1f} s de calcul + {K_VERIF} vérifications CST estimées)")

print("\n=== Point d'équilibre (hypothèse : optimisation directe économe en N simulations, NON testée) ===")
rows = []
for label, n_sims in {f"jeu complet ({N_SIM} sim. mesurées + {N_VERIF} vérifications)": None,
                      "jeu réduit (200 simulations, extrapolé de la courbe d'apprentissage)": 200}.items():
    b = build if n_sims is None else n_sims * T_MOY + T_TUNE + T_TRAIN
    print(f"\n{label} : construction {b/3600:.2f} h")
    for N in (50, 100, 200):
        gain = N * T_MOY - per_opt
        eq = b / gain if gain > 0 else float("nan")
        print(f"  N = {N:3d} : optimisation directe {N*T_MOY/60:5.1f} min | équilibre après {eq:.1f} cibles")
        rows.append(dict(scenario=label, N_direct=N, direct_min=N * T_MOY / 60,
                         construction_h=b / 3600, cibles_equilibre=eq))

pd.DataFrame(rows).to_csv("results/tables/timing_summary.csv", index=False)
print("\nTableau enregistré : results/tables/timing_summary.csv")