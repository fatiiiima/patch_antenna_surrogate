import os, warnings
import numpy as np, pandas as pd, torch, torch.nn as nn, yaml
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel as C, Matern, WhiteKernel
from sklearn.metrics import mean_absolute_error, r2_score
from dataset import load, get_xy

warnings.filterwarnings("ignore")
seed = yaml.safe_load(open("config.yaml"))["seed"]
torch.set_default_dtype(torch.float64)

def mlp_fit_predict(Xtr, ytr, Xte, width=64, depth=3, lr=3e-3, wd=1e-6,
                    epochs=3000, n_models=5):
    sx = StandardScaler().fit(Xtr)
    sy = StandardScaler().fit(ytr.reshape(-1, 1))
    xt = torch.tensor(sx.transform(Xtr))
    yt = torch.tensor(sy.transform(ytr.reshape(-1, 1)))
    xe = torch.tensor(sx.transform(Xte))
    preds = []
    for m in range(n_models):                    # ensemble de 5 réseaux
        torch.manual_seed(seed + m)
        layers, d = [], Xtr.shape[1]
        for _ in range(depth):
            layers += [nn.Linear(d, width), nn.SiLU()]
            d = width
        net = nn.Sequential(*layers, nn.Linear(d, 1))
        opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=wd)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
        for _ in range(epochs):
            opt.zero_grad()
            nn.functional.mse_loss(net(xt), yt).backward()
            opt.step()
            sched.step()
        with torch.no_grad():
            preds.append(net(xe).numpy())
    return sy.inverse_transform(np.mean(preds, axis=0)).ravel()

def gpr_fit_predict(Xtr, ytr, Xte):
    kern = (C(1.0) * Matern(length_scale=[1.0] * 3, length_scale_bounds=(1e-2, 1e2), nu=2.5)
            + WhiteKernel(1e-3, (1e-8, 1.0)))
    m = make_pipeline(StandardScaler(),
                      GaussianProcessRegressor(kern, normalize_y=True,
                                               n_restarts_optimizer=5, random_state=seed))
    return m.fit(Xtr, ytr).predict(Xte)

g, ltr, lte = load()
sets = {"grid": g, "lhs": ltr, "grid+lhs": pd.concat([g, ltr], ignore_index=True)}
rows = []
for sname, tr in sets.items():
    for tgt in ["s11_min", "f_res", "bw"]:
        Xtr, ytr = get_xy(tr, tgt)
        Xte, yte = get_xy(lte, tgt)
        for mname, fn in {"MLP": mlp_fit_predict, "GPR": gpr_fit_predict}.items():
            p = fn(Xtr, ytr, Xte)
            r = dict(train=sname, n_train=len(ytr), target=tgt, model=mname,
                     MAE=mean_absolute_error(yte, p), R2=r2_score(yte, p),
                     bias=float(np.mean(p - yte)))
            rows.append(r)
            print(f"{sname:9s} {tgt:8s} {mname:3s} n={len(ytr):3d} MAE={r['MAE']:.3f}", flush=True)

res = pd.DataFrame(rows)
os.makedirs("results/tables", exist_ok=True)
res.to_csv("results/tables/mlp_vs_gpr.csv", index=False)
for tgt in ["s11_min", "f_res", "bw"]:
    s = res[res.target == tgt]
    print(f"\n===== {tgt} : MAE ({'dB' if tgt == 's11_min' else 'MHz'}) sur test_lhs =====")
    print(s.pivot_table(index="model", columns="train", values="MAE").round(2))
    print("--- R2")
    print(s.pivot_table(index="model", columns="train", values="R2").round(3))
print("\nEffectifs :", res.groupby(["train", "target"]).n_train.first().to_dict())