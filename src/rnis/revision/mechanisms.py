"""
mechanisms.py — mécanismes de données manquantes (directive D14).

MCAR : chaque ligne est masquée avec probabilité r.
MAR  : p_i = sigmoid(a + 2 z_i), z = variable observée standardisée la plus corrélée à f_max (hors cible).
MNAR : même formule avec z = f_max standardisée (auto-masquage). Test de résistance seulement :
       V est tiré parmi les lignes observées, donc aucune méthode n'est censée corriger ce biais.
L'intercept a est trouvé par dichotomie pour que mean(p_i) = r.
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
    """Nom de la variable (hors f_max et cible) la plus corrélée en valeur absolue à f_max."""
    num = df.select_dtypes(include=[np.number]).drop(columns=[fmax, target], errors="ignore")
    num = num.loc[:, num.std() > 0]
    return num.corrwith(df[fmax]).abs().idxmax()


def missing_mask(n, rate, rng, mechanism="MCAR", z=None, slope=2.0):
    """Masque booléen (True = manquant) de longueur n ; z requis pour MAR / MNAR."""
    rate = float(rate) / 100.0 if float(rate) >= 1.0 else float(rate)
    if mechanism == "MCAR":
        return rng.random(n) < rate
    if z is None:
        raise ValueError(f"z requis pour le mécanisme {mechanism}")
    zs = standardize(z)
    p = _sigmoid(intercept_for_rate(zs, rate, slope) + slope * zs)
    return rng.random(n) < p
