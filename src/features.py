
import numpy as np


def extract(f, s11_db, thr=-10.0, fwin=None):
    """
    f : fréquences en GHz
    s11_db : S11 en dB
    thr : seuil de bande passante en dB
    fwin : fenêtre fréquentielle (fmin, fmax)

    f_min_s11 : fréquence du minimum de S11
    f_res : fréquence retenue comme résonance si S11_min < thr
    bw : bande passante sous le seuil, en MHz
    """

    f = np.asarray(f)
    s11_db = np.asarray(s11_db)

    if fwin is not None:
        mask = (f >= fwin[0]) & (f <= fwin[1])
        f, s11_db = f[mask], s11_db[mask]

    if len(f) < 3:
        raise ValueError("Fenêtre fréquentielle insuffisante.")

    i = int(np.argmin(s11_db))

    f_min = float(f[i])
    s_min = float(s11_db[i])

    out = {
        "f_min_s11": f_min,
        "f_res": np.nan,
        "s11_min": s_min,
        "dip_interior": bool(0 < i < len(f) - 1),   # minimum non collé au bord
        "resonance_found": False,
        "bw": 0.0,
        "bw_edge": False
    }

    # Pas de minimum suffisamment profond
    if s_min >= thr:
        return out

    out["f_res"] = f_min
    out["resonance_found"] = True

    lo = i
    while lo > 0 and s11_db[lo - 1] < thr:
        lo -= 1

    hi = i
    while hi < len(f) - 1 and s11_db[hi + 1] < thr:
        hi += 1

    # La bande sous le seuil touche une limite de la fenêtre :
    # sa largeur est tronquée et ne doit pas être considérée exacte.
    if lo == 0 or hi == len(f) - 1:
        out["bw"] = np.nan
        out["bw_edge"] = True
        return out

    def crossing(a, b):
        return f[a] + (thr - s11_db[a]) * (
            f[b] - f[a]
        ) / (s11_db[b] - s11_db[a])

    f_low = crossing(lo - 1, lo)
    f_high = crossing(hi, hi + 1)

    out["bw"] = float((f_high - f_low) * 1000.0)

    return out


def read_s1p(path):
    import skrf as rf
    n = rf.Network(path)
    return n.f / 1e9, n.s_db[:, 0, 0]
