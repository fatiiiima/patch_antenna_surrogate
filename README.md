# Modèle de substitution pour antenne patch : CST + apprentissage automatique

Un réseau de neurones (MLP, PyTorch) prédit la fréquence de résonance, le S11 minimal et la
bande passante d'un patch micro-ruban à partir de sa géométrie (W, L, xf). Le modèle sert
ensuite à rechercher des géométries à 2,45 GHz, vérifiées par simulation CST.

## Résultats principaux

Test indépendant : 50 simulations CST jamais utilisées pour entraîner ni régler.

| Grandeur | n test | MLP : MAE [IC 95 %] | GPR : MAE [IC 95 %] |
|---|---|---|---|
| S11_min | 50 | 0,18 dB [0,11 ; 0,27] | 0,43 dB [0,26 ; 0,63] |
| f_res | 33 | 1,22 MHz [0,82 ; 1,67] | 1,36 MHz [0,93 ; 1,84] |
| Bande passante à −10 dB | 33 | 0,24 MHz [0,17 ; 0,34] | 0,33 MHz [0,23 ; 0,45] |

- Le MLP est meilleur que le GPR sur S11_min. Sur f_res et la bande passante, la différence
  n'est pas démontrée avec 33 points résonants.
- Les 8 géométries optimisées ont été simulées dans CST : erreur moyenne de 1,5 MHz sur f_res,
  0,33 dB sur S11_min et 0,16 MHz sur la bande passante. Les 8 respectent S11(2,45 GHz) < −20 dB,
  dont une seulement de 0,02 dB.
- **Géométrie retenue** : W = 42,56 mm, L = 27,16 mm, xf = 9,17 mm. CST donne S11(2,45 GHz) = −34,4 dB
  et 82,9 MHz de bande passante.
- Temps : 375 simulations CST = 95 min (15,3 s en moyenne). Une évaluation du modèle coûte au plus 31 µs ;
  200 000 géométries prennent 6 s (environ 35 jours dans CST). Construire le modèle coûte environ 2 h
  (réglage estimé), une nouvelle cible environ 1 min.

## Périmètre

- Paramètres : W [32, 44] mm, L [27, 31] mm, xf [3, 10] mm (sonde, par rapport au centre du patch)
- Substrat : FR-4 (lossy) de la bibliothèque CST, εr = 4,3, tan δ = 0,025, h = 1,6 mm
- Simulateur : CST Studio Suite Learning Edition 2026, solveur temporel, 1 à 4 GHz,
  critère d'arrêt −40 dB, port discret 50 Ω
- Extraction : mode fondamental dans la fenêtre 1,8 à 3,0 GHz ; f_res et la bande passante
  seulement si S11 passe sous −10 dB
- Python 3.11.0 ; bibliothèques dans `requirements.txt`

## Données

| Jeu | Points | Plan | Rôle |
|---|---|---|---|
| Grille | 125 | 5 × 5 × 5 | entraînement |
| LHS | 200 | LHS centré (congruence) | entraînement |
| Test | 50 | suite R3 | test indépendant, utilisé une seule fois |
| Candidats | 8 | sortie de l'optimisation | vérification |
| Anciens runs | 4 | tests initiaux | contrôle, hors modèle |

Le pool d'entraînement final fait 325 points (environ 204 résonants). 3 000 points issus
d'une formule analytique (`data/processed/features_analytic.csv`) ont été générés mais ne sont
pas utilisés dans les modèles.

## Organisation

```
config.yaml            bornes, graine, cible (2,45 GHz, S11 < −20 dB), fenêtre d'extraction
data/raw/cst/          exports ASCII de CST (S11 de chaque simulation)
data/processed/        grandeurs extraites (CSV)
data/designs/          plans d'expériences (LHS, test)
src/                   scripts Python
results/tables/        métriques, candidats, vérification, temps
results/figures/       figures
results/summary.md     tableaux de synthèse
```

## Reproduire

Les simulations CST se font à la main (l'édition Learning Edition ne propose pas de macros) :
balayage de la grille, balayage du paramètre `k` pour le LHS et le test (W, L et xf sont des
expressions de `k`, voir `data/designs/`), export ASCII des courbes S11, puis 8 simulations
de vérification dans `data/raw/cst/verify/`.

```
pip install -r requirements.txt
python src/make_lhs.py
python src/make_test_design.py
python src/parse_cst_export.py data/raw/cst/export_cst_125.txt grid
python src/parse_cst_export.py data/raw/cst/export_cst_lhs.txt lhs
python src/parse_cst_export.py data/raw/cst/export_cst_test.txt test
python src/check_test.py
python src/make_splits.py
python src/baselines.py
python src/mlp.py
python src/tune_mlp.py
python src/cv_gpr.py
python src/learning_curve.py
python src/final_eval.py          # évaluation sur le test 
python src/optimize.py
python src/verify.py
python src/final_check.py
python src/make_figures.py
python src/fig_domain.py
python src/make_report_tables.py
python src/timing_summary.py
```

L'entraînement fixe la graine de `config.yaml`. Deux exécutions de `optimize.py` ont donné les
mêmes 8 candidats sur ce poste .

## Figures

- `results/figures/parity.png` : prédit contre simulé (test)
- `results/figures/residuals.png` : erreurs de prédiction
- `results/figures/learning_curve.png` : erreur en fonction du nombre de points
- `results/figures/domain_vs_candidates.png` : domaine simulé et candidats
- `results/figures/candidates_cst_vs_pred.png` : 8 courbes CST et point prédit


## Licence

Les données ont été produites avec CST Studio Suite Learning Edition, dont la licence est réservée à un usage personnel et éducatif.