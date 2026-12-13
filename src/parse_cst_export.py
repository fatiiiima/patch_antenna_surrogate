import numpy as np, pandas as pd, yaml
from features import extract
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
def parse_blocks(path):
    blocks, cur = [], None
    for line in open(path, encoding="utf-8", errors="ignore"):
        line = line.strip()
        if line.startswith("#Parameters"):
            if cur and cur["f"]:
                blocks.append(cur)
            p = {k: float(v) for k, v in re.findall(r"(\w+)=([^;}\s]+)", line)}
            cur = {"params": p, "run": None, "f": [], "s": []}
        elif line.startswith("#"):
            m = re.search(r"\((\d+)\)", line)
            if m and cur is not None and cur["run"] is None:
                cur["run"] = int(m.group(1))
        elif line and cur is not None:
            a, b = line.split()[:2]
            cur["f"].append(float(a)); cur["s"].append(float(b))
    if cur and cur["f"]:
        blocks.append(cur)
    return blocks

if __name__ == "__main__":
    path, tag = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else "grid")
    cfg = yaml.safe_load(open("config.yaml"))
    fwin = cfg["f_window_ghz"]

    rows, curves, f_ref = [], [], None
    for b in parse_blocks(path):
        f, s = np.array(b["f"]), np.array(b["s"])
        f_ref = f if f_ref is None else f_ref
        if len(f) != len(f_ref):
            print("courbe de longueur différente, ignorée (run", b["run"], ")"); continue
        p = b["params"]
        rows.append(dict(run=b["run"], k=p.get("k", np.nan), W=p["W"], L=p["L"], xf=p["xf"],
                         er=p["er"], h=p["h"], **extract(f, s, fwin=fwin)))
        curves.append(s)
    df, curves = pd.DataFrame(rows), np.array(curves)
    print(f"{len(df)} blocs lus | er : {df.er.unique()} | h : {df.h.unique()}")

    keep = ~df.duplicated(subset=["W", "L", "xf"], keep="last").values
    df, curves = df[keep].reset_index(drop=True), curves[keep]
    if tag in ("lhs", "test"):
        m = df.k.notna().values
        df, curves = df[m].reset_index(drop=True), curves[m]
        print(f"{len(df)} simulations {tag.upper()} conservées")

    if tag == "grid":                      # sépare les anciens runs
        g = cfg["grid"]
        on = (df.W.isin(g["W"]) & df.L.isin(g["L"]) & df.xf.isin(g["xf"])).values
        print(f"{on.sum()} points de grille, {(~on).sum()} hors grille")
        df[~on].drop(columns=["er", "h","k"]).to_csv("data/processed/features_cst_old_runs.csv", index=False)
        df, curves = df[on].reset_index(drop=True), curves[on]

    df["edge"] = ((df.f_min_s11 - fwin[0] < 0.02) | (fwin[1] - df.f_min_s11 < 0.02))
    print("f_min_s11 au bord de la fenêtre :", int(df.edge.sum()),
          "| BW = 0 :", int((df.bw == 0).sum()),
          "| S11_min > -10 dB :", int((df.s11_min > -10).sum()))
    df.drop(columns=["er", "h", "edge"]).to_csv(f"data/processed/features_cst_{tag}.csv", index=False)
    np.savez(f"data/raw/cst/curves_{tag}.npz", f=f_ref, s11=curves)
    print(df.describe().T[["min", "mean", "max"]])