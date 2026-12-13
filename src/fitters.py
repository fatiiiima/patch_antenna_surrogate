import warnings; warnings.filterwarnings("ignore")
import numpy as np, torch, torch.nn as nn, yaml
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel as C, Matern, WhiteKernel

seed = yaml.safe_load(open("config.yaml"))["seed"]
torch.set_default_dtype(torch.float64)

def fit_mlp(Xtr, ytr, width=64, depth=3, lr=3e-3, wd=1e-6, epochs=3000, n_models=5):
    sx = StandardScaler().fit(Xtr)
    sy = StandardScaler().fit(ytr.reshape(-1, 1))
    xt = torch.tensor(sx.transform(Xtr)); yt = torch.tensor(sy.transform(ytr.reshape(-1, 1)))
    nets = []
    for m in range(n_models):
        torch.manual_seed(seed + m)
        layers, d = [], Xtr.shape[1]
        for _ in range(depth):
            layers += [nn.Linear(d, width), nn.SiLU()]; d = width
        net = nn.Sequential(*layers, nn.Linear(d, 1))
        opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=wd)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
        for _ in range(epochs):
            opt.zero_grad(); nn.functional.mse_loss(net(xt), yt).backward(); opt.step(); sch.step()
        nets.append(net.eval())

    def predict(X, return_std=False):
        xe = torch.tensor(sx.transform(np.atleast_2d(X)))
        with torch.no_grad():
            p = np.stack([n(xe).numpy().ravel() for n in nets])      # (n_models, n)
        p = sy.inverse_transform(p.reshape(-1, 1)).reshape(p.shape)
        return (p.mean(0), p.std(0)) if return_std else p.mean(0)
    return predict

def fit_gpr(Xtr, ytr):
    kern = (C(1.0) * Matern(length_scale=[1.0] * 3, length_scale_bounds=(1e-2, 1e2), nu=2.5)
            + WhiteKernel(1e-3, (1e-6, 1.0)))
    m = make_pipeline(StandardScaler(),
                      GaussianProcessRegressor(kern, normalize_y=True, n_restarts_optimizer=10,
                                               random_state=seed))
    return m.fit(Xtr, ytr).predict