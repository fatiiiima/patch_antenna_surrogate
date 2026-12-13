import os, warnings
import numpy as np, pandas as pd, yaml
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel as C, Matern, WhiteKernel
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from dataset import load, get_xy

warnings.filterwarnings("ignore")
seed = yaml.safe_load(open("config.yaml"))["seed"]
os.makedirs("results/tables", exist_ok=True)

def models():
    kern = (C(1.0) * Matern(length_scale=[1.0] * 3, length_scale_bounds=(1e-2, 1e2), nu=2.5)
            + WhiteKernel(1e-3, (1e-8, 1.0)))
    return {
        "Ridge": make_pipeline(StandardScaler(), Ridge(1.0)),
        "Poly3+Ridge": make_pipeline(StandardScaler(), PolynomialFeatures(3), Ridge(1e-2)),
        "RandomForest": RandomForestRegressor(500, random_state=seed),
        "GradBoost": GradientBoostingRegressor(random_state=seed),
        "GPR": make_pipeline(StandardScaler(),
                             GaussianProcessRegressor(kern, normalize_y=True,
                                                      n_restarts_optimizer=5, random_state=seed)),
    }

g, ltr, lte = load()
rows = []
for tname, tr in {"grid": g, "lhs": ltr}.items():
    evals = {"test_lhs": lte}
    if tname == "lhs":
        evals["grid_all"] = g          # test croisé : le LHS prédit la grille
    for tgt in ["s11_min", "f_res", "bw"]:
        Xtr, ytr = get_xy(tr, tgt)
        for mname, m in models().items():
            m.fit(Xtr, ytr)
            for ename, ev in evals.items():
                Xe, ye = get_xy(ev, tgt)
                p = m.predict(Xe)
                r = dict(train=tname, n_train=len(ytr), target=tgt, model=mname,
                         eval=ename, n_eval=len(ye),
                         MAE=mean_absolute_error(ye, p),
                         RMSE=float(np.sqrt(mean_squared_error(ye, p))),
                         R2=r2_score(ye, p), bias=float(np.mean(p - ye)))
                if tgt == "s11_min":    # adapté ou non, déduit de la prédiction
                    r["acc_adapte"] = float(np.mean((p < -10) == (ye < -10)))
                rows.append(r)

res = pd.DataFrame(rows)
res.to_csv("results/tables/baselines.csv", index=False)
pd.set_option("display.width", 200)
for tgt in ["s11_min", "f_res", "bw"]:
    s = res[res.target == tgt]
    print(f"\n===== {tgt} : MAE ({'dB' if tgt == 's11_min' else 'MHz'}) =====")
    print(s.pivot_table(index="model", columns=["train", "eval"], values="MAE").round(2))
    print(f"--- {tgt} : R2")
    print(s.pivot_table(index="model", columns=["train", "eval"], values="R2").round(3))
    if tgt == "s11_min":
        print("--- précision adapté / non adapté")
        print(s.pivot_table(index="model", columns=["train", "eval"], values="acc_adapte").round(3))
print("\nEffectifs :", res.groupby(["train", "target"]).n_train.first().to_dict())