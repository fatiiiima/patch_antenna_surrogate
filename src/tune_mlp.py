import json, optuna, numpy as np, yaml
from sklearn.model_selection import KFold
from dataset import load_pool, get_xy
from fitters import fit_mlp, fit_gpr

optuna.logging.set_verbosity(optuna.logging.WARNING)
seed = yaml.safe_load(open("config.yaml"))["seed"]
pool = load_pool()
best, cv = {}, {}

for tgt in ["s11_min", "f_res", "bw"]:
    X, y = get_xy(pool, tgt)
    folds = list(KFold(5, shuffle=True, random_state=seed).split(X))

    def objective(trial):
        p = dict(width=trial.suggest_categorical("width", [32, 64, 128]),
                 depth=trial.suggest_int("depth", 2, 4),
                 lr=trial.suggest_float("lr", 1e-3, 1e-2, log=True),
                 wd=trial.suggest_float("wd", 1e-8, 1e-4, log=True))
        errs = [np.mean(np.abs(fit_mlp(X[a], y[a], epochs=1500, n_models=1, **p)(X[b]) - y[b]))
                for a, b in folds]
        return float(np.mean(errs))

    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=25)
    best[tgt] = study.best_params
    gpr_err = np.mean([np.mean(np.abs(fit_gpr(X[a], y[a])(X[b]) - y[b])) for a, b in folds])
    cv[tgt] = dict(n=len(y), mlp_cv_mae=study.best_value, gpr_cv_mae=float(gpr_err))
    print(tgt, cv[tgt], best[tgt], flush=True)

json.dump(best, open("results/models/best_params.json", "w"), indent=2)
json.dump(cv, open("results/tables/cv_summary.json", "w"), indent=2)