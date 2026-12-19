"""
baselines.py — méthodes de référence et contrôles de la révision v2 (directives D6 à D12).

Convention commune (identique au protocole neutrosophique) :
  - « fit »  : lignes d'entraînement observées hors de V (ajustement des modèles) ;
  - « val »  : V, lignes d'entraînement observées réservées à la calibration ;
  - « test » : lignes de test dont f_max est masquée (seule évaluation).
La cible n'est jamais une entrée : X ne contient que les variables explicatives (sans f_max ni cible).
Toutes les fonctions sont déterministes pour une seed donnée.
"""
import time
import numpy as np
from scipy.optimize import minimize
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer, KNNImputer
from sklearn.linear_model import BayesianRidge
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

from rnis.core.neutro_protocol import (
    scalar_calibration, centre_fitness, decode, conformal_quantile, ALPHA, GAMMA,
)


def _stack(X_fit, x_fit, X_test):
    """Matrice [X | f_max] : lignes fit complètes, lignes test avec f_max = NaN."""
    top = np.column_stack([X_fit, x_fit])
    bot = np.column_stack([X_test, np.full(len(X_test), np.nan)])
    return top, bot


# ---------------------------------------------------------------------------
# D6. MICE (m = 20 imputations, BayesianRidge, sample_posterior=True)
# ---------------------------------------------------------------------------
def mice_pi(X_fit, x_fit, X_test, seed, m=20, max_iter=10, lo_q=5.0, hi_q=95.0, fast=True):
    """
    Renvoie (point, lo, hi) : moyenne des m tirages et percentiles 5 / 95 (MICE-PI).
    random_state = seed * 100 + j, j = 0..m-1.

    fast=True (une seule variable masquée, lignes fit complètes) : IterativeImputer ajuste alors un
    BayesianRidge par variable à chaque itération, mais seul celui de f_max sert à la transformation, et
    il est identique à chaque itération (les données d'ajustement ne changent pas). Chaque tirage vaut
    donc mu(x) + sigma(x) * N(0, 1), avec (mu, sigma) = BayesianRidge(X_fit -> x_fit).predict(return_std=True).
    On tire ce bruit avec la même seed seed * 100 + j. Même loi que la version complète, à une fraction
    du coût (51 variables x 10 itérations x 20 imputations évitées sur Life_Style).
    fast=False : IterativeImputer complet (nécessaire pour le masquage multi-variables, D15).
    """
    if fast:
        br = BayesianRidge().fit(X_fit, x_fit)
        mu, sd = br.predict(X_test, return_std=True)
        draws = np.stack([mu + sd * np.random.default_rng(seed * 100 + j).standard_normal(len(mu)) for j in range(m)])
    else:
        top, bot = _stack(X_fit, x_fit, X_test)
        draws = np.empty((m, len(X_test)))
        for j in range(m):
            imp = IterativeImputer(estimator=BayesianRidge(), sample_posterior=True,
                                   max_iter=max_iter, random_state=seed * 100 + j)
            imp.fit(top)
            draws[j] = imp.transform(bot)[:, -1]
    return draws.mean(axis=0), np.percentile(draws, lo_q, axis=0), np.percentile(draws, hi_q, axis=0)


# ---------------------------------------------------------------------------
# D7. missForest (IterativeImputer + RandomForestRegressor)
# ---------------------------------------------------------------------------
def missforest(X_fit, x_fit, X_test, seed, n_estimators=100, max_iter=10, fast=True):
    """
    fast=True (une seule variable masquée, lignes fit complètes) : le résultat de IterativeImputer est
    exactement RandomForestRegressor(random_state=seed).fit(X_fit, x_fit).predict(X_test) (même forêt,
    les autres modèles ne modifient aucune valeur) ; le test unitaire le vérifie à l'identique.
    fast=False : IterativeImputer complet (masquage multi-variables, D15).
    """
    rf = RandomForestRegressor(n_estimators=n_estimators, n_jobs=1, random_state=seed)
    if fast:
        return rf.fit(X_fit, x_fit).predict(X_test)
    top, bot = _stack(X_fit, x_fit, X_test)
    imp = IterativeImputer(estimator=rf, max_iter=max_iter, initial_strategy="mean", random_state=seed)
    imp.fit(top)
    return imp.transform(bot)[:, -1]


# ---------------------------------------------------------------------------
# D8. KNNImputer (k = 5, poids = distance, variables standardisées sur fit)
# ---------------------------------------------------------------------------
def knn_impute(X_fit, x_fit, X_test, n_neighbors=5):
    top, bot = _stack(X_fit, x_fit, X_test)
    sc = StandardScaler().fit(top)
    imp = KNNImputer(n_neighbors=n_neighbors, weights="distance").fit(sc.transform(top))
    out = sc.inverse_transform(imp.transform(sc.transform(bot)))
    return out[:, -1]


# ---------------------------------------------------------------------------
# D9. Régression quantile conformalisée (CQR, Romano et al., 2019)
# ---------------------------------------------------------------------------
def cqr(X_fit, x_fit, X_val, x_val, X_test, seed, a=0.10, **lgbm_kw):
    """Quantiles LightGBM a/2 et 1-a/2 sur fit, correction conforme Q sur V. Renvoie (lo, hi, Q)."""
    from lightgbm import LGBMRegressor
    kw = dict(random_state=seed, verbose=-1, n_jobs=1)
    kw.update(lgbm_kw)
    q_lo = LGBMRegressor(objective="quantile", alpha=a / 2, **kw).fit(X_fit, x_fit)
    q_hi = LGBMRegressor(objective="quantile", alpha=1 - a / 2, **kw).fit(X_fit, x_fit)
    E = np.maximum(q_lo.predict(X_val) - x_val, x_val - q_hi.predict(X_val))
    Q = conformal_quantile(E, 1 - a)
    return q_lo.predict(X_test) - Q, q_hi.predict(X_test) + Q, Q


# ---------------------------------------------------------------------------
# D10. Quantile empirique par groupe (EQ-group) : contrôle clé de H3
# ---------------------------------------------------------------------------
def weighted_quantile_higher(r, w, q):
    """
    Plus petite valeur r_(i) dont le poids cumulé dépasse strictement q * sum(w). À poids égaux, c'est
    le quantile np.quantile(r, q, method='higher') (à une statistique d'ordre près quand q n n'est pas entier).
    """
    o = np.argsort(r, kind="stable")
    cw = np.cumsum(w[o])
    return float(r[o][min(np.searchsorted(cw, q * cw[-1], side="right"), len(r) - 1)])


def eq_group_halfwidth(x_hat_val, x_val, groups_val, K, coverage=0.90, weighted=False):
    """
    weighted=False (D10, tel que demandé) : h_k = quantile empirique 0,90 (method='higher') de
    r = |x - x_hat| / |x_hat| dans le groupe k, sans correction pour échantillon fini.

    weighted=True : quantile 0,90 de r pondéré par |x_hat|. C'est le minimiseur EXACT du score de
    Winkler de l'intervalle x_hat ± h|x_hat| : la dérivée de sum_i [2h|x_hat_i| + (2/a)(|e_i| - h|x_hat_i|)_+]
    s'annule quand sum_i |x_hat_i| 1{r_i > h} = a sum_i |x_hat_i|. Les deux versions coïncident quand
    |x_hat| varie peu dans le groupe ; elles divergent quand x_hat s'approche de 0.
    Un groupe vide reçoit le quantile global.
    """
    rel = np.abs(x_val - x_hat_val) / (np.abs(x_hat_val) + 1e-12)
    w = np.abs(x_hat_val)
    q = (lambda r, ww: weighted_quantile_higher(r, ww, coverage)) if weighted else \
        (lambda r, ww: float(np.quantile(r, coverage, method="higher")))
    glob = q(rel, w)
    return np.array([q(rel[groups_val == k], w[groups_val == k]) if np.any(groups_val == k) else glob
                     for k in range(K)])


def eq_group(x_hat_val, x_val, groups_val, x_hat_test, groups_test, K, coverage=0.90, weighted=False):
    h = eq_group_halfwidth(x_hat_val, x_val, groups_val, K, coverage, weighted)[groups_test] * np.abs(x_hat_test)
    return x_hat_test - h, x_hat_test + h


# ---------------------------------------------------------------------------
# D11. Calibration scalaire avec rétrécissement (même CV à 5 plis dans V que le centre)
# ---------------------------------------------------------------------------
def scalar_shrinkage(x_hat_val, x_val, groups_val, K, seed, rho_grid=(0.0, 0.25, 0.5, 0.75, 1.0), n_folds=5):
    """Renvoie (rho*, c_k). Imputation : x_hat * (1 + rho* (c_k - 1)). À égalité, le plus petit rho."""
    rho_grid = np.asarray(rho_grid, dtype=float)
    sse = np.zeros(len(rho_grid))
    for tr, te in KFold(n_folds, shuffle=True, random_state=seed).split(x_hat_val):
        c = scalar_calibration(x_hat_val[tr], x_val[tr], groups_val[tr], K)[groups_val[te]]
        pred = x_hat_val[te][None, :] * (1.0 + rho_grid[:, None] * (c[None, :] - 1.0))
        sse += np.sum((x_val[te][None, :] - pred) ** 2, axis=1)
    rho = float(rho_grid[np.flatnonzero(sse <= sse.min() * (1 + 1e-12))[0]])
    return rho, scalar_calibration(x_hat_val, x_val, groups_val, K)


def apply_scalar_shrinkage(x_hat, groups, rho, c_k):
    return x_hat * (1.0 + rho * (c_k[groups] - 1.0))


# ---------------------------------------------------------------------------
# D12. Centre en forme close et largeur par L-BFGS-B (pour juger le GA)
# ---------------------------------------------------------------------------
def ridge_lambda_equiv(x_hat, x_true, K, eta, alpha=ALPHA):
    """
    lambda' qui rend la pénalité ridge équivalente au terme eta du GA (étape 1).
    Le GA minimise RMSE/sd + eta * mean_k(T_k² + F_k²). Pour un décalage s_k = alpha T_k - gamma F_k
    (alpha = gamma), le couple (T, F) de norme minimale donne T_k² + F_k² = s_k² / alpha², d'où la
    pénalité (eta / (K alpha²)) sum_k s_k². En linéarisant la racine autour de s = 0
    (d RMSE / d SSE = 1 / (2 n RMSE_0)), le problème équivaut à min SSE + lambda' sum_k s_k² avec
        lambda' = 2 n sd RMSE_0 eta / (K alpha²).
    """
    n = len(x_true)
    sd = np.std(x_true) + 1e-12
    rmse0 = np.sqrt(np.mean((x_true - x_hat) ** 2))
    return 2.0 * n * sd * rmse0 * eta / (K * alpha ** 2)


def closed_form_shift(x_hat, x_true, groups, K, lam, bound=0.1):
    """s_k = sum x_hat (x - x_hat) / (sum x_hat² + lambda'), borné à [-0,1 ; 0,1]."""
    num = np.bincount(groups, weights=x_hat * (x_true - x_hat), minlength=K)
    den = np.bincount(groups, weights=x_hat ** 2, minlength=K) + lam
    return np.clip(num / den, -bound, bound)


def ga_shift(theta, K, alpha=ALPHA, gamma=GAMMA):
    tif = decode(np.asarray(theta, dtype=float), K)
    return alpha * tif[:, 0] - gamma * tif[:, 2]


def lbfgs_width(tif_centre, K, fit_objective, x0=0.5):
    """
    Étape 3 par L-BFGS-B sur le même objectif (Winkler) que le GA, T et F gelés, I in [0, 1]^K,
    initialisé à I_k = 0,5. Renvoie (theta, secondes).
    """
    t0 = time.perf_counter()
    base = decode(np.asarray(tif_centre, dtype=float), K).copy()

    def f(I):
        t = base.copy(); t[:, 1] = I
        return fit_objective(t.ravel())

    res = minimize(f, np.full(K, x0), method="L-BFGS-B", bounds=[(0.0, 1.0)] * K)
    base[:, 1] = res.x
    return base.ravel(), time.perf_counter() - t0
