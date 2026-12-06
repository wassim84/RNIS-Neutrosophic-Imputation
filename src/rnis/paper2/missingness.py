"""
missingness.py
==============
Mécanismes de missingness simulés pour le deuxième papier (piste P2).

Notations : pour une colonne masquée $x$ et un taux cible $r$, chaque ligne $i$ est masquée
indépendamment avec la probabilité $p_i$.

- MCAR : $p_i = r$ (identique au protocole v2.6).
- MAR  : $p_i = \\sigma(s\\, z_i + b)$, où $z_i$ est la valeur standardisée d'une feature
         toujours observée (le « driver ») ; la missingness dépend d'une variable observée.
- MNAR : même forme avec $z_i$ = valeur standardisée de $x$ elle-même (auto-masquage) ;
         la missingness dépend de la valeur qui manque.

L'intercept $b$ est calibré par bisection pour que $\\frac{1}{n}\\sum_i p_i = r$, ce qui rend les
trois mécanismes comparables au même taux. $s > 0$ masque surtout les grandes valeurs.

Les masques ne sont pas des étapes apprises : ils simulent le processus générateur des données.
Ils sont tirés séparément sur le train et sur le test, comme en v2.6.
"""

import numpy as np

MECHANISMS = ("MCAR", "MAR", "MNAR")


def _sigmoid(x):
    return 0.5 * (1.0 + np.tanh(0.5 * x))


def calibrate_intercept(z, rate, strength=1.0, tol=1e-10, max_iter=200):
    """Intercept b tel que mean(sigmoid(strength * z + b)) = rate (bisection vectorisée sur z)."""
    lo, hi = -50.0, 50.0
    for _ in range(max_iter):
        mid = 0.5 * (lo + hi)
        if np.mean(_sigmoid(strength * z + mid)) < rate:
            lo = mid
        else:
            hi = mid
        if hi - lo < tol:
            break
    return 0.5 * (lo + hi)


def _standardise(v):
    v = np.asarray(v, dtype=float)
    mu = np.nanmean(v)
    sd = np.nanstd(v) + 1e-12
    z = (v - mu) / sd
    return np.where(np.isfinite(z), z, 0.0)


def mask_probabilities(mechanism, n, rate, driver=None, self_values=None, strength=1.0):
    """Probabilités p_i de masquage (vecteur de longueur n)."""
    mechanism = mechanism.upper()
    if mechanism == "MCAR":
        return np.full(n, float(rate))
    if mechanism == "MAR":
        if driver is None:
            raise ValueError("MAR demande une feature 'driver' toujours observée")
        z = _standardise(driver)
    elif mechanism == "MNAR":
        if self_values is None:
            raise ValueError("MNAR demande les valeurs de la colonne masquée")
        z = _standardise(self_values)
    else:
        raise ValueError(f"Mécanisme inconnu : {mechanism} (attendu : {MECHANISMS})")
    b = calibrate_intercept(z, float(rate), strength)
    return _sigmoid(strength * z + b)


def draw_mask(rng, p, eligible=None):
    """
    Tirage de Bernoulli vectorisé. Un nombre aléatoire est tiré pour CHAQUE ligne, même non
    éligible, pour garder le même flux aléatoire qu'en v2.6. Les lignes non éligibles (valeur
    manquante réelle) ne sont jamais masquées. Au moins une ligne masquée et une observée parmi
    les éligibles, comme dans run_level.
    """
    u = rng.random(len(p))
    m = u < p
    if eligible is None:
        eligible = np.ones(len(p), dtype=bool)
    m &= eligible
    elig_idx = np.flatnonzero(eligible)
    if len(elig_idx) >= 2:
        if not m[elig_idx].any():
            m[elig_idx[rng.integers(0, len(elig_idx))]] = True
        if m[elig_idx].all():
            m[elig_idx[rng.integers(0, len(elig_idx))]] = False
    return m


def simulate_masks(df, idx, columns, mechanism, rate, rng, mar_driver=None, strength=1.0):
    """
    Masques simulés sur les lignes idx pour chaque colonne de `columns`.

    Retourne dict colonne -> masque booléen aligné sur idx (True = masqué par la simulation).
    Les valeurs manquantes réelles (NaN dans df) ne sont pas éligibles.
    """
    rate = float(rate) / 100.0 if float(rate) >= 1.0 else float(rate)
    masks = {}
    for col in columns:
        vals = df.loc[idx, col].to_numpy(dtype=float)
        eligible = np.isfinite(vals)
        drv = None
        if mechanism.upper() == "MAR":
            drv_col = mar_driver.get(col) if isinstance(mar_driver, dict) else mar_driver
            if drv_col is None:
                raise ValueError(f"Pas de driver MAR pour {col} (champ mar_driver de la fiche dataset)")
            drv = df.loc[idx, drv_col].to_numpy(dtype=float)
        p = mask_probabilities(mechanism, len(idx), rate, driver=drv,
                               self_values=np.where(eligible, vals, np.nan), strength=strength)
        masks[col] = draw_mask(rng, p, eligible)
    return masks
