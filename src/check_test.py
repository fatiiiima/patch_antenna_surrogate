import numpy as np, pandas as pd, yaml
from scipy.spatial.distance import cdist

cfg = yaml.safe_load(open("config.yaml"))
B, names = cfg["bounds_lhs"], ["W", "L", "xf"]
lb = np.array([B[n][0] for n in names]); ub = np.array([B[n][1] for n in names])
nz = lambda d: (d[names].values - lb) / (ub - lb)
tr = pd.concat([pd.read_csv("data/processed/features_cst_grid.csv"),
                pd.read_csv("data/processed/features_cst_lhs.csv")])
te = pd.read_csv("data/processed/features_cst_test.csv")
d = cdist(nz(te), nz(tr)).min(axis=1)
print(f"distance test→entraînement (coordonnées normalisées) : min {d.min():.3f} | médiane {np.median(d):.3f}")