import pandas as pd
from scipy.stats import qmc

def make_doe(cfg, n, seed):
    names = list(cfg["bounds"])
    lb = [cfg["bounds"][k][0] for k in names]
    ub = [cfg["bounds"][k][1] for k in names]
    u = qmc.LatinHypercube(d=len(names), seed=seed).random(n)
    df = pd.DataFrame(qmc.scale(u, lb, ub), columns=names).round(3)
    df.insert(0, "id", range(len(df)))
    return df