
import numpy as np
import pandas as pd
import yaml

from sampling import make_doe
from analytic import s11_curve
from features import extract

cfg = yaml.safe_load(open("config.yaml"))

f = np.linspace(*cfg["f_range_ghz"], cfg["n_freq_analytic"])

# Données analytiques
df = make_doe(cfg, cfg["n_analytic"], seed=cfg["seed"])

rows = [
    extract(
        f,
        s11_curve(r.W, r.L, r.xf, f, **cfg["fixed"]),
        fwin=cfg["f_window_ghz"]
    )
    for r in df.itertuples()
]

out = pd.concat([df, pd.DataFrame(rows)], axis=1)

out.to_csv("data/processed/features_analytic.csv", index=False)

print(out.describe().T[["min", "mean", "max"]])
