import numpy as np

C = 299.792458  # mm·GHz

def eps_eff(W, h, er):
    return (er + 1) / 2 + (er - 1) / 2 * (1 + 12 * h / W) ** -0.5

def delta_L(W, h, ee):
    return 0.412 * h * ((ee + 0.3) * (W / h + 0.264)) / ((ee - 0.258) * (W / h + 0.8))

def f_res(W, L, h=1.6, er=4.4):
    ee = eps_eff(W, h, er)
    return C / (2 * (L + 2 * delta_L(W, h, ee)) * np.sqrt(ee))      # GHz

def s11_curve(W, L, xf, f, er=4.4, h=1.6, tand=0.02):
    f0 = f_res(W, L, h, er)
    lam0 = C / f0                                                   # mm
    G1 = W / (120 * lam0) * (1 - (2 * np.pi * h / lam0) ** 2 / 24)
    R_edge = 1 / (2 * G1)
    R_in = R_edge * np.sin(np.pi * xf / L) ** 2                     # xf = écart au centre
    bw_frac = 3.77 * (er - 1) / er**2 * (W / L) * (h / lam0)        # VSWR < 2
    Q_rad = 1 / (np.sqrt(2) * bw_frac)
    Q = 1 / (1 / Q_rad + tand)
    Z = R_in / (1 + 1j * Q * (f / f0 - f0 / f))
    gamma = (Z - 50) / (Z + 50)
    return 20 * np.log10(np.abs(gamma) + 1e-12)