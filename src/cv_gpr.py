import json, warnings, numpy as np, yaml
from sklearn.model_selection import KFold
from dataset import load_pool, get_xy
from fitters import fit_gpr

warnings.filterwarnings("ignore")
seed = yaml.safe_load(open("config.yaml"))["seed"]
pool = load_pool()
cv = json.load(open("results/tables/cv_summary.json"))

for tgt in ["s11_min", "f_res", "bw"]:
    X, y = get_xy(pool, tgt)
    folds = KFold(5, shuffle=True, random_state=seed).split(X)
    err = np.mean([np.mean(np.abs(fit_gpr(X[a], y[a])(X[b]) - y[b])) for a, b in folds])
    print(f"{tgt}: GPR CV MAE  ancien = {cv[tgt]['gpr_cv_mae']:.3f}  nouveau = {err:.3f}")
    cv[tgt]["gpr_cv_mae_old"] = cv[tgt]["gpr_cv_mae"]
    cv[tgt]["gpr_cv_mae"] = float(err)

json.dump(cv, open("results/tables/cv_summary.json", "w"), indent=2)