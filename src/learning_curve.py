import json, numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
from dataset import load_pool, get_xy
from fitters import fit_mlp, fit_gpr

best = json.load(open("results/models/best_params.json"))
pool, rows = load_pool(), []
for tgt in ["s11_min", "f_res", "bw"]:
    X, y = get_xy(pool, tgt)
    for rep in range(3):                                   # 3 découpages
        Xa, Xv, ya, yv = train_test_split(X, y, test_size=0.2, random_state=rep)
        for n in [40, 80, 120, 160, int(0.8 * len(y))]:
            n = min(n, len(ya)); Xs, ys = Xa[:n], ya[:n]
            for name, fn in {"MLP": lambda A, b: fit_mlp(A, b, n_models=3, **best[tgt]),
                             "GPR": fit_gpr}.items():
                rows.append(dict(target=tgt, rep=rep, n=n, model=name,
                                 MAE=np.mean(np.abs(fn(Xs, ys)(Xv) - yv))))
res = pd.DataFrame(rows)
res.to_csv("results/tables/learning_curve.csv", index=False)
print(res.groupby(["target", "model", "n"]).MAE.agg(["mean", "std"]).round(3))