import re, numpy as np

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