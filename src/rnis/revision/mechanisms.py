"""
mechanisms.py — missing-data mechanisms (directive D14).

MCAR: each row is masked with probability r.
MAR : p_i = sigmoid(a + 2 z_i), z = standardised observed variable most correlated with f_max (target excluded).
MNAR: same formula with z = standardised f_max (self-masking). Stress test only:
       V is drawn from the observed rows, so no method is expected to correct this bias.
The intercept a is found by bisection so that mean(p_i) = r.
"""
import numpy as np


def _sigmoid(t):
    return 1.0 / (1.0 + np.exp(-t))


def intercept_for_rate(z, rate, slope=2.0, tol=1e-10, max_iter=200):
    lo, hi = -50.0, 50.0
    for _ in range(max_iter):
        mid = 0.5 * (lo + hi)
        if np.mean(_sigmoid(mid + slope * z)) < rate:
            lo = mid
        else:
            hi = mid
        if hi - lo < tol:
            break
    return 0.5 * (lo + hi)


def standardize(v):
    v = np.asarray(v, dtype=float)
    return (v - v.mean()) / (v.std() + 1e-12)


def mar_driver(df, fmax, target):
    """Name of the variable (excluding f_max and the target) with the largest absolute correlation with f_max."""
    num = df.select_dtypes(include=[np.number]).drop(columns=[fmax, target], errors="ignore")
    num = num.loc[:, num.std() > 0]
    return num.corrwith(df[fmax]).abs().idxmax()


def missing_mask(n, rate, rng, mechanism="MCAR", z=None, slope=2.0):
    """Boolean mask (True = missing) of length n; z is required for MAR / MNAR."""
    rate = float(rate) / 100.0 if float(rate) >= 1.0 else float(rate)
    if mechanism == "MCAR":
        return rng.random(n) < rate
    if z is None:
        raise ValueError(f"z is required for mechanism {mechanism}")
    zs = standardize(z)
    p = _sigmoid(intercept_for_rate(zs, rate, slope) + slope * zs)
    return rng.random(n) < p
