import numpy as np, pandas as pd, yaml

cfg = yaml.safe_load(open("config.yaml"))
l = pd.read_csv("data/processed/features_cst_lhs.csv")
idx = np.random.default_rng(cfg["seed"]).permutation(len(l))
n_test = cfg["n_test"]
l.iloc[idx[:n_test]].sort_values("k").to_csv("data/processed/lhs_test.csv", index=False)
l.iloc[idx[n_test:]].sort_values("k").to_csv("data/processed/lhs_train.csv", index=False)
for name in ["lhs_train", "lhs_test"]:
    d = pd.read_csv(f"data/processed/{name}.csv")
    print(name, len(d), "lignes | résonants :", int(d.resonance_found.sum()))