import math, numpy as np, pandas as pd, yaml
from scipy.spatial.distance import pdist

cfg = yaml.safe_load(open("config.yaml"))
n, names, B = cfg["n_lhs"], ["W", "L", "xf"], cfg["bounds_lhs"]
lb = np.array([B[k][0] for k in names])
ub = np.array([B[k][1] for k in names])

def design(a):
    return ((np.outer(np.arange(n), a) % n) + 0.5) / n

units = [a for a in range(2, n) if math.gcd(a, n) == 1]
rng = np.random.default_rng(cfg["seed"])
cands = []
for _ in range(5000):
    a = rng.choice(units, 3, replace=False)
    u = design(a)
    c = np.abs(np.corrcoef(u.T)[np.triu_indices(3, 1)]).max()
    cands.append((c, pdist(u).min(), tuple(int(x) for x in a)))

good = [x for x in cands if x[0] < 0.1]
c, d, a = max(good, key=lambda x: x[1]) if good else min(cands)
print(f"a = {a} | corrélation max = {c:.3f} | distance min = {d:.4f}")

u = design(a)
df = pd.DataFrame(lb + u * (ub - lb), columns=names)
df.insert(0, "k", range(n))
df.round(4).to_csv("data/designs/doe_lhs.csv", index=False)
print("\nPoint k = 7 attendu dans CST :", df.loc[7, names].round(4).to_dict())

print("\nExpressions CST, variante Mod :")
for nm, ai, lo, hi in zip(names, a, lb, ub):
    print(f"{nm} = {lo} + {hi-lo}*((Mod({ai}*k,{n})+0.5)/{n})")
print("\nExpressions CST, variante Int :")
for nm, ai, lo, hi in zip(names, a, lb, ub):
    print(f"{nm} = {lo} + {hi-lo}*(({ai}*k-{n}*Int({ai}*k/{n})+0.5)/{n})")