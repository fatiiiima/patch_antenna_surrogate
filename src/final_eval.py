import json, os, numpy as np, pandas as pd
from dataset import load_pool, load_test, get_xy
from fitters import fit_mlp, fit_gpr

best = json.load(open("results/models/best_params.json"))
pool, test = load_pool(), load_test()

def ci(err, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    m = [rng.choice(err, len(err)).mean() for _ in range(n)]
    return np.percentile(m, [2.5, 97.5])

rows, os_ = [], os.makedirs("results/tables", exist_ok=True)
for tgt in ["s11_min", "f_res", "bw"]:
    Xtr, ytr = get_xy(pool, tgt); Xte, yte = get_xy(test, tgt)
    preds = {"MLP": fit_mlp(Xtr, ytr, **best[tgt])(Xte), "GPR": fit_gpr(Xtr, ytr)(Xte)}
    for name, p in preds.items():
        err = np.abs(p - yte); lo, hi = ci(err)
        r = dict(target=tgt, model=name, n_train=len(ytr), n_test=len(yte),
                 MAE=err.mean(), CI_low=lo, CI_high=hi, bias=float(np.mean(p - yte)),
                 max_err=err.max())
        if tgt == "s11_min":
            r["acc_adapte"] = float(np.mean((p < -10) == (yte < -10)))
        rows.append(r)
    pd.DataFrame({"y_true": yte, **{f"y_{k}": v for k, v in preds.items()}}).to_csv(
        f"results/tables/test_predictions_{tgt}.csv", index=False)

res = pd.DataFrame(rows)
res.to_csv("results/tables/final_test.csv", index=False)
print(res.round(3).to_string(index=False))