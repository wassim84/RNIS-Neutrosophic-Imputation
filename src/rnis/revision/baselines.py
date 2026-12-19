"""
baselines.py — reference methods and controls for the v2 revision (directives D6 to D12).

Common convention (identical to the neutrosophic protocol):
  - "fit"  : observed training rows outside V (model fitting);
  - "val"  : V, observed training rows held out for calibration;
  - "test" : test rows whose f_max is masked (evaluation only).
The target is never an input: X holds only the explanatory variables (neither f_max nor the target).
All functions are deterministic for a given seed.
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
    """Matrix [X | f_max]: complete fit rows, test rows with f_max = NaN."""
    top = np.column_stack([X_fit, x_fit])
    bot = np.column_stack([X_test, np.full(len(X_test), np.nan)])
    return top, bot


# ---------------------------------------------------------------------------
# D6. MICE (m = 20 imputations, BayesianRidge, sample_posterior=True)
# ---------------------------------------------------------------------------
def mice_pi(X_fit, x_fit, X_test, seed, m=20, max_iter=10, lo_q=5.0, hi_q=95.0, fast=True):
    """
    Returns (point, lo, hi): mean of the m draws and 5th / 95th percentiles (MICE-PI).
    random_state = seed * 100 + j, j = 0..m-1.

    fast=True (a single masked variable, complete fit rows): IterativeImputer then fits one
    BayesianRidge per variable at each iteration, but only the f_max one is used by transform, and
    it is identical at every iteration (the fitting data do not change). Each draw is therefore
    mu(x) + sigma(x) * N(0, 1), with (mu, sigma) = BayesianRidge(X_fit -> x_fit).predict(return_std=True).
    The noise is drawn with the same seed, seed * 100 + j. Same distribution as the full version, at a fraction
    of the cost (51 variables x 10 iterations x 20 imputations avoided on Life_Style).
    fast=False: full IterativeImputer (required for multi-variable masking, D15).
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
    fast=True (a single masked variable, complete fit rows): the IterativeImputer result is
    exactly RandomForestRegressor(random_state=seed).fit(X_fit, x_fit).predict(X_test) (same forest;
    the other models change no value); the unit test checks this exactly.
    fast=False: full IterativeImputer (multi-variable masking, D15).
    """
    rf = RandomForestRegressor(n_estimators=n_estimators, n_jobs=1, random_state=seed)
    if fast:
        return rf.fit(X_fit, x_fit).predict(X_test)
    top, bot = _stack(X_fit, x_fit, X_test)
    imp = IterativeImputer(estimator=rf, max_iter=max_iter, initial_strategy="mean", random_state=seed)
    imp.fit(top)
    return imp.transform(bot)[:, -1]


# ---------------------------------------------------------------------------
# D8. KNNImputer (k = 5, distance weights, variables standardised on fit)
# ---------------------------------------------------------------------------
def knn_impute(X_fit, x_fit, X_test, n_neighbors=5):
    top, bot = _stack(X_fit, x_fit, X_test)
    sc = StandardScaler().fit(top)
    imp = KNNImputer(n_neighbors=n_neighbors, weights="distance").fit(sc.transform(top))
    out = sc.inverse_transform(imp.transform(sc.transform(bot)))
    return out[:, -1]


# ---------------------------------------------------------------------------
# D9. Conformalized quantile regression (CQR, Romano et al., 2019)
# ---------------------------------------------------------------------------
def cqr(X_fit, x_fit, X_val, x_val, X_test, seed, a=0.10, **lgbm_kw):
    """LightGBM quantiles a/2 and 1-a/2 on fit, conformal correction Q on V. Returns (lo, hi, Q)."""
    from lightgbm import LGBMRegressor
    kw = dict(random_state=seed, verbose=-1, n_jobs=1)
    kw.update(lgbm_kw)
    q_lo = LGBMRegressor(objective="quantile", alpha=a / 2, **kw).fit(X_fit, x_fit)
    q_hi = LGBMRegressor(objective="quantile", alpha=1 - a / 2, **kw).fit(X_fit, x_fit)
    E = np.maximum(q_lo.predict(X_val) - x_val, x_val - q_hi.predict(X_val))
    Q = conformal_quantile(E, 1 - a)
    return q_lo.predict(X_test) - Q, q_hi.predict(X_test) + Q, Q


# ---------------------------------------------------------------------------
# D10. Per-group empirical quantile (EQ-group): the key control for H3
# ---------------------------------------------------------------------------
def weighted_quantile_higher(r, w, q):
    """
    Smallest value r_(i) whose cumulative weight strictly exceeds q * sum(w). With equal weights this is
    np.quantile(r, q, method='higher') (up to one order statistic when q n is not an integer).
    """
    o = np.argsort(r, kind="stable")
    cw = np.cumsum(w[o])
    return float(r[o][min(np.searchsorted(cw, q * cw[-1], side="right"), len(r) - 1)])


def eq_group_halfwidth(x_hat_val, x_val, groups_val, K, coverage=0.90, weighted=False):
    """
    weighted=False (D10, as requested): h_k = empirical 0.90 quantile (method='higher') of
    r = |x - x_hat| / |x_hat| in group k, without finite-sample correction.

    weighted=True: 0.90 quantile of r weighted by |x_hat|. This is the EXACT minimiser of the Winkler
    score of the interval x_hat ± h|x_hat|: the derivative of sum_i [2h|x_hat_i| + (2/a)(|e_i| - h|x_hat_i|)_+]
    vanishes when sum_i |x_hat_i| 1{r_i > h} = a sum_i |x_hat_i|. The two versions coincide when
    |x_hat| varies little within the group; they diverge when x_hat approaches 0.
    An empty group receives the global quantile.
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
# D11. Scalar calibration with shrinkage (same 5-fold CV inside V as the centre)
# ---------------------------------------------------------------------------
def scalar_shrinkage(x_hat_val, x_val, groups_val, K, seed, rho_grid=(0.0, 0.25, 0.5, 0.75, 1.0), n_folds=5):
    """Returns (rho*, c_k). Imputation: x_hat * (1 + rho* (c_k - 1)). Ties go to the smallest rho."""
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
# D12. Closed-form centre and L-BFGS-B width (to assess the GA)
# ---------------------------------------------------------------------------
def ridge_lambda_equiv(x_hat, x_true, K, eta, alpha=ALPHA):
    """
    lambda' that makes the ridge penalty equivalent to the GA eta term (stage 1).
    The GA minimises RMSE/sd + eta * mean_k(T_k² + F_k²). For a shift s_k = alpha T_k - gamma F_k
    (alpha = gamma), the minimum-norm pair (T, F) gives T_k² + F_k² = s_k² / alpha², hence the
    penalty (eta / (K alpha²)) sum_k s_k². Linearising the square root around s = 0
    (d RMSE / d SSE = 1 / (2 n RMSE_0)), the problem is equivalent to min SSE + lambda' sum_k s_k² with
        lambda' = 2 n sd RMSE_0 eta / (K alpha²).
    """
    n = len(x_true)
    sd = np.std(x_true) + 1e-12
    rmse0 = np.sqrt(np.mean((x_true - x_hat) ** 2))
    return 2.0 * n * sd * rmse0 * eta / (K * alpha ** 2)


def closed_form_shift(x_hat, x_true, groups, K, lam, bound=0.1):
    """s_k = sum x_hat (x - x_hat) / (sum x_hat² + lambda'), clipped to [-0.1, 0.1]."""
    num = np.bincount(groups, weights=x_hat * (x_true - x_hat), minlength=K)
    den = np.bincount(groups, weights=x_hat ** 2, minlength=K) + lam
    return np.clip(num / den, -bound, bound)


def ga_shift(theta, K, alpha=ALPHA, gamma=GAMMA):
    tif = decode(np.asarray(theta, dtype=float), K)
    return alpha * tif[:, 0] - gamma * tif[:, 2]


def lbfgs_width(tif_centre, K, fit_objective, x0=0.5):
    """
    Stage 3 by L-BFGS-B on the same (Winkler) objective as the GA, T and F frozen, I in [0, 1]^K,
    initialised at I_k = 0.5. Returns (theta, seconds).
    """
    t0 = time.perf_counter()
    base = decode(np.asarray(tif_centre, dtype=float), K).copy()

    def f(I):
        t = base.copy(); t[:, 1] = I
        return fit_objective(t.ravel())

    res = minimize(f, np.full(K, x0), method="L-BFGS-B", bounds=[(0.0, 1.0)] * K)
    base[:, 1] = res.x
    return base.ravel(), time.perf_counter() - t0
