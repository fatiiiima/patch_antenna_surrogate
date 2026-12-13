import numpy as np, pandas as pd

FEATS = ["W", "L", "xf"]
S11_CLIP = -40.0   # sous -40 dB, la profondeur du creux dépend du bruit numérique

def load():
    g = pd.read_csv("data/processed/features_cst_grid.csv")
    tr = pd.read_csv("data/processed/lhs_train.csv")
    te = pd.read_csv("data/processed/lhs_test.csv")
    return g, tr, te

def get_xy(df, target):
    if target == "s11_min":                       # toutes les lignes
        d, y = df, np.clip(df.s11_min.values, S11_CLIP, None)
    elif target == "f_res":                       # cas résonants seulement
        d = df[df.resonance_found]
        y = d.f_res.values * 1000.0               # MHz
    elif target == "bw":                          # résonants, bande non tronquée
        d = df[df.resonance_found & df.bw.notna()]
        y = d.bw.values                           # MHz
    else:
        raise ValueError(target)
    return d[FEATS].values, y
def load_pool():
    g = pd.read_csv("data/processed/features_cst_grid.csv")
    l = pd.read_csv("data/processed/features_cst_lhs.csv")
    return pd.concat([g, l], ignore_index=True)

def load_test():
    return pd.read_csv("data/processed/features_cst_test.csv")