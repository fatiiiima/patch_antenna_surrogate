import numpy as np, pandas as pd, yaml
cfg = yaml.safe_load(open("config.yaml"))
B, names = cfg["bounds_lhs"], ["W", "L", "xf"]
a = np.array([0.8191725134, 0.6710436067, 0.5497004779])   # suite R3
k = np.arange(1, 51)[:, None]
u = (k * a + 0.5) % 1.0
lb = np.array([B[n][0] for n in names]); ub = np.array([B[n][1] for n in names])
df = pd.DataFrame(lb + u * (ub - lb), columns=names)
df.insert(0, "k", range(1, 51))
df.round(4).to_csv("data/designs/doe_test.csv", index=False)
print(df.loc[6].round(4).to_dict(), "<- k = 7")
for nm, ai, lo, hi in zip(names, a, lb, ub):
    print(f"{nm} = {lo} + {hi-lo}*(k*{ai}+0.5-Int(k*{ai}+0.5))")