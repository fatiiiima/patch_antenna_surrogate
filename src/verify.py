import glob, re, numpy as np, pandas as pd, yaml
from features import extract

cfg = yaml.safe_load(open("config.yaml"))
cand = pd.read_csv("results/tables/candidates.csv")
files = sorted(glob.glob("data/raw/cst/verify/verify_*.txt"))
if len(files) != len(cand):
    print(f"ATTENTION : {len(files)} fichiers pour {len(cand)} candidats")

def read_curve(path):
    f, s, params = [], [], None
    for line in open(path, encoding="utf-8", errors="ignore"):
        line = line.strip()
        if line.startswith("#Parameters"):
            params = {k: float(v) for k, v in re.findall(r"(\w+)=([^;}\s]+)", line)}
        elif line and not line.startswith("#"):
            a, b = line.split()[:2]
            f.append(float(a)); s.append(float(b))
    return np.array(f), np.array(s), params

rows = []
for i, path in enumerate(files[:len(cand)]):
    f, s, p = read_curve(path)
    c = cand.iloc[i]
    if p and not all(abs(p[k] - c[k]) < 0.01 for k in ["W", "L", "xf"]):
        print(f"ATTENTION {path} : paramètres {p} différents du candidat {i}")
    o = extract(f, s, fwin=cfg["f_window_ghz"])
    rows.append(dict(cst_s11=o["s11_min"], cst_f_MHz=o["f_res"] * 1000,
                     cst_fmin_MHz=o["f_min_s11"] * 1000, cst_bw=o["bw"]))

m = cand.iloc[:len(rows)].reset_index(drop=True).join(pd.DataFrame(rows))
m["err_s11"] = m.pred_s11 - m.cst_s11
m["err_f_MHz"] = m.pred_f_MHz - m.cst_f_MHz
m["err_bw"] = m.pred_bw - m.cst_bw
F0, lim = cfg["target"]["f0_ghz"] * 1000, cfg["target"]["s11_max_db"]
m["respecte_cible"] = ((m.cst_f_MHz - F0).abs() <= 5) & (m.cst_s11 < lim)
pd.set_option("display.width", 200)
print(m[["W", "L", "xf", "pred_f_MHz", "cst_f_MHz", "pred_s11", "cst_s11",
         "pred_bw", "cst_bw", "respecte_cible"]].round(2).to_string(index=False))
print("\nErreur absolue moyenne :", m[["err_s11", "err_f_MHz", "err_bw"]].abs().mean().round(3).to_dict())
m.to_csv("results/tables/verification.csv", index=False)

