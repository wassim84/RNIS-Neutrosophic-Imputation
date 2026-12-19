"""
neutro_rowwise.py
=================
Row-by-row heteroscedastic neutrosophic correction of the WHOLE f_max column.
The column contains missing values AND observed values that may be erroneous,
with uncertainty that varies from one row to another.

Continuous chromosome of 3K + n real genes in [0, 1] (n = number of rows in the dataset):
  - 3K group genes: one (T, I, F) triplet per quantile group of x_hat (as in neutro_protocol);
  - n row genes      : an individual correction u_i = 2 * g_i - 1 in [-1, 1].

Decodage :
  c_i   = x_hat_i * (1 + alpha * T_g - gamma * F_g)       group-corrected centre
  x*_i  = c_i + u_i * kappa * sigma_i                      corrected row value
  [lo, hi] = x*_i -/+ width * I_g * sigma_i                heteroscedastic interval

No true value enters the correction: only the (noisy) observed values,
the features (without the target) and the models fitted on train are used.
Fournit :
  - inject_corruption
  - reference_and_uncertainty
  - row_triplets
  - knn_edges
  - decode_rowwise
  - RowwiseObjective
  - coop_ga
  - correct_column
  - run_level_rowwise
"""

import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.base import clone
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold, train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from rnis.core.grid_search_utils import _base_estimator

CLEAN, MISSING, NOISY, GROSS = 0, 1, 2, 3

DEFAULTS = {
    "noise_rate": 10, "noise_scale": 0.15, "gross_rate": 3, "gross_factor": 4.0,
    "n_folds": 5, "robust_refit": True,
    "n_groups": 5, "min_per_group": 30, "knn_k": 10,
    "alpha": 0.1, "gamma": 0.1, "kappa": 3.0, "width": 3.0, "trust_scale": 2.0,
    "mu": 0.05, "nu": 0.05, "eta": 0.01, "eta_group": 0.01, "lambda": 1.0,
    "huber_delta": 1.345, "target_coverage": 0.9, "z_threshold": 3.0,
    "ga": {"population_size": 30, "generations": 15, "cycles": 3, "block_size": 250,
           "crossover_prob": 0.5, "mutation_rate": 0.02, "sigma": 0.1, "tournament_k": 3},
}


def rowwise_cfg(cfg):
    """Merge the 'rowwise' section of the config with the default values."""
    rw = {**DEFAULTS, **cfg.get("rowwise", {})}
    rw["ga"] = {**DEFAULTS["ga"], **cfg.get("rowwise", {}).get("ga", {})}
    return rw


def _rate(r):
    """Accept a rate in % (10) or as a fraction (0.1)."""
    r = float(r)
    return r / 100.0 if r >= 1.0 else r


def inject_corruption(x_true, rng, missing_rate, noise_rate, noise_scale, gross_rate, gross_factor):
    """
    Corrupt the column in a controlled way (the draws do not depend on the values):
      - MISSING : masked value (NaN);
      - NOISY   : heteroscedastic noise x + N(0, (noise_scale * |x|)^2);
      - GROSS   : gross error x +/- gross_factor * std(observed x).
    Returns (x_obs, status).
    """
    n = len(x_true)
    m, p, g = _rate(missing_rate), _rate(noise_rate), _rate(gross_rate)
    if m + p + g >= 1.0:
        raise ValueError(f"missing + noise + gross = {m + p + g:.2f} >= 1")
    r = rng.random(n)
    eps = rng.normal(0.0, 1.0, n)
    sign = rng.choice([-1.0, 1.0], n)

    status = np.full(n, CLEAN, dtype=int)
    status[r < m] = MISSING
    status[(r >= m) & (r < m + p)] = NOISY
    status[(r >= m + p) & (r < m + p + g)] = GROSS

    x_obs = np.asarray(x_true, dtype=float).copy()
    spread = np.std(x_obs[status != MISSING])
    noisy, gross = status == NOISY, status == GROSS
    x_obs[noisy] += eps[noisy] * noise_scale * np.abs(x_obs[noisy])
    x_obs[gross] += sign[gross] * gross_factor * spread
    x_obs[status == MISSING] = np.nan
    return x_obs, status


def _make_regressor(name, seed):
    est = _base_estimator(name, seed=seed)
    if est is None:
        est = Ridge(random_state=seed)
    return Pipeline([("scaler", StandardScaler()), ("reg", est)])


def _cross_fit(model, X, y, fit_idx, other_idx, keep, folds):
    """
    Out-of-fold predictions for fit_idx, mean of the fold models for other_idx.
    keep (boolean on fit_idx) excludes rows from training without excluding them from prediction.
    """
    oof = np.empty(len(fit_idx))
    other = np.zeros(len(other_idx))
    for tr, te in folds:
        tr = tr[keep[tr]]
        m = clone(model).fit(X[fit_idx[tr]], y[fit_idx[tr]])
        oof[te] = m.predict(X[fit_idx[te]])
        if len(other_idx):
            other += m.predict(X[other_idx]) / len(folds)
    return oof, other


def _scatter(n, idx, values):
    out = np.zeros(n)
    out[idx] = values
    return out


def _robust_scale(r):
    return 1.4826 * np.median(np.abs(r - np.median(r))) + 1e-12


def reference_and_uncertainty(X, x_obs, train_mask, regressor_name, seed=42, n_folds=5, robust_refit=True):
    """
    Step A: reference x_hat and local uncertainty sigma for EACH row.
      - observed training rows: out-of-fold predictions (a row is never predicted by a
        model that has seen it, otherwise the model learns the error);
      - other rows (missing training rows, the whole test set): mean of the fold models.
      - robust_refit: second pass without the rows whose robust residual is > 3.5.
      - sigma: ExtraTrees on |out-of-fold residual| (suspect rows excluded), sigma = sqrt(pi/2) E|r|.
    """
    n = len(x_obs)
    fit_idx = np.where(train_mask & ~np.isnan(x_obs))[0]
    other_idx = np.setdiff1d(np.arange(n), fit_idx)
    y = np.nan_to_num(x_obs)
    folds = list(KFold(n_splits=max(2, min(n_folds, len(fit_idx))), shuffle=True, random_state=seed).split(fit_idx))
    model = _make_regressor(regressor_name, seed)

    keep = np.ones(len(fit_idx), dtype=bool)
    oof, other = _cross_fit(model, X, y, fit_idx, other_idx, keep, folds)
    r = y[fit_idx] - oof
    keep = np.abs(r - np.median(r)) <= 3.5 * _robust_scale(r)
    if robust_refit and not keep.all():
        oof, other = _cross_fit(model, X, y, fit_idx, other_idx, keep, folds)
        r = y[fit_idx] - oof

    x_hat = np.empty(n)
    x_hat[fit_idx], x_hat[other_idx] = oof, other
    # a reference outside the observed training range is not plausible
    x_hat = np.clip(x_hat, y[fit_idx][keep].min(), y[fit_idx][keep].max())

    Xs = np.column_stack([X, x_hat])
    sig_model = ExtraTreesRegressor(n_estimators=100, min_samples_leaf=20, random_state=seed, n_jobs=1)
    sig_oof, sig_other = _cross_fit(sig_model, Xs, _scatter(n, fit_idx, np.abs(r)), fit_idx, other_idx, keep, folds)
    sigma = np.empty(n)
    sigma[fit_idx], sigma[other_idx] = sig_oof, sig_other
    sigma *= np.sqrt(np.pi / 2.0)
    sigma = np.maximum(sigma, max(0.1 * np.median(sigma), 1e-9))
    return x_hat, sigma, fit_idx[~keep]


def row_triplets(x_obs, x_hat, sigma, trust_scale=2.0):
    """
    Step B: per-row neutrosophic triplet derived from the data (not evolved).
      observed : T = exp(-z^2 / (2 s^2)), F = 1 - T, I = sigma / max(sigma)
      missing  : T = 0, F = 0, I = 1
    """
    obs = ~np.isnan(x_obs)
    z = np.where(obs, (np.nan_to_num(x_obs) - x_hat) / sigma, 0.0)
    T = np.where(obs, np.exp(-z ** 2 / (2.0 * trust_scale ** 2)), 0.0)
    F = np.where(obs, 1.0 - T, 0.0)
    I = np.where(obs, sigma / sigma.max(), 1.0)
    return T, I, F, z


def knn_edges(X_scaled, k=10):
    """Unique undirected edges (i < j) of the k-nearest-neighbour graph."""
    k = min(k, len(X_scaled) - 1)
    _, nbr = NearestNeighbors(n_neighbors=k + 1).fit(X_scaled).kneighbors(X_scaled)
    i = np.repeat(np.arange(len(X_scaled)), k + 1)
    j = nbr.ravel()
    keep = i != j
    pairs = np.unique(np.sort(np.column_stack([i[keep], j[keep]]), axis=1), axis=0)
    return pairs[:, 0], pairs[:, 1]


def decode_rowwise(theta, K):
    """Decode the 3K + n gene chromosome: K x 3 matrix (T, I, F) and corrections u in [-1, 1]."""
    return theta[:3 * K].reshape(K, 3), 2.0 * theta[3 * K:] - 1.0


def _huber(r, d):
    a = np.abs(r)
    return np.where(a <= d, 0.5 * r ** 2, d * (a - 0.5 * d))


class RowwiseObjective:
    """
    GA cost function (to be minimised):
      J = (1/n) [ sum_obs T_i huber((x*_i - x_obs_i) / sigma_i)       robust fidelity to the observations
                  + sum_all mu (kappa u_i)^2 + eta |u_i| ]             prior towards the centre + parsimony
          + nu / |E| sum_(i,j) (e_i - e_j)^2,  e = (x* - x_hat) / sigma  kNN smoothing of the residuals
          + lambda |PICP_obs - target_cov|                             coverage of [c -/+ width I sigma]
          + eta_group mean(T_g^2 + F_g^2)                              group regularisation
    Only the kNN term couples the rows; it justifies the joint genetic optimisation.
    """

    def __init__(self, x_obs, x_hat, sigma, weights, groups, K, ei, ej, rw):
        self.obs = ~np.isnan(x_obs)
        self.x_obs = np.nan_to_num(x_obs)
        self.x_hat, self.sigma, self.w = x_hat, sigma, weights
        self.groups, self.K, self.n = groups, K, len(x_obs)
        self.ei, self.ej = ei, ej
        self.n_edges = max(1, len(ei))
        self.rw = rw
        # row -> edge incidence, for the local evaluation of a block
        e = np.arange(len(ei))
        self.inc = sparse.csr_matrix((np.ones(2 * len(ei)), (np.r_[ei, ej], np.r_[e, e])), shape=(self.n, len(ei)))

    def center(self, tif):
        """tif (..., K, 3) -> centre (..., n)."""
        g = self.groups
        return self.x_hat * (1.0 + self.rw["alpha"] * tif[..., g, 0] - self.rw["gamma"] * tif[..., g, 2])

    def _row_cost(self, xs, u, rows):
        rw = self.rw
        obs = self.obs[rows]
        r = (xs - self.x_obs[rows]) / self.sigma[rows]
        fid = np.sum(self.w[rows] * obs * _huber(r, rw["huber_delta"]), axis=-1)
        prior = np.sum(rw["mu"] * (rw["kappa"] * u) ** 2 + rw["eta"] * np.abs(u), axis=-1)
        return (fid + prior) / self.n

    def _edge_cost(self, e_i, e_j):
        return self.rw["nu"] * np.sum((e_i - e_j) ** 2, axis=-1) / self.n_edges

    def full(self, thetas):
        """Cost of complete populations thetas (P, 3K + n)."""
        rw, K = self.rw, self.K
        tif = thetas[:, :3 * K].reshape(-1, K, 3)
        u = 2.0 * thetas[:, 3 * K:] - 1.0
        c = self.center(tif)
        xs = c + u * rw["kappa"] * self.sigma
        e = (xs - self.x_hat) / self.sigma
        half = rw["width"] * tif[:, self.groups, 1] * self.sigma
        picp = np.mean(np.abs(self.x_obs[self.obs] - c[:, self.obs]) <= half[:, self.obs], axis=1)
        return (self._row_cost(xs, u, slice(None))
                + self._edge_cost(e[:, self.ei], e[:, self.ej])
                + rw["lambda"] * np.abs(picp - rw["target_coverage"])
                + rw["eta_group"] * np.mean(tif[:, :, 0] ** 2 + tif[:, :, 2] ** 2, axis=1))

    def block(self, rows, u_pop, u_base, c):
        """
        Local cost of a block of rows (groups frozen): terms of the block's rows and of the edges touching them.
        Differs from the full cost by a constant, hence the same minimiser.
        """
        kap = self.rw["kappa"]
        xs = c[rows] + u_pop * kap * self.sigma[rows]
        e_base = (c - self.x_hat) / self.sigma + u_base * kap
        e_blk = (c[rows] - self.x_hat[rows]) / self.sigma[rows] + u_pop * kap
        edges = np.unique(self.inc[rows].indices)
        pos = np.full(self.n, -1)
        pos[rows] = np.arange(len(rows))

        def endpoint(idx):
            v = np.broadcast_to(e_base[idx], (len(u_pop), len(idx))).copy()
            m = pos[idx] >= 0
            v[:, m] = e_blk[:, pos[idx[m]]]
            return v

        return self._row_cost(xs, u_pop, rows) + self._edge_cost(endpoint(self.ei[edges]), endpoint(self.ej[edges]))


def _ga(fit_batch, init, rng, pop=30, gens=15, cx=0.5, mut=0.02, sigma=0.1, k=3):
    """
    Continuous GA with population-level fitness evaluation: tournament k, uniform crossover,
    Gaussian mutation (scalar or per-gene mut), elitism of 1. The initial population
    contains init unchanged, so the result is never worse than init.
    """
    d = len(init)
    P = np.vstack([init, np.clip(init + rng.normal(0.0, sigma, (pop - 1, d)), 0.0, 1.0)])
    f = fit_batch(P)
    for _ in range(gens):
        elite = P[f.argmin()].copy()
        t = rng.integers(0, pop, size=(pop - 1, 2, k))
        w = np.take_along_axis(t, f[t].argmin(axis=2)[..., None], axis=2)[..., 0]
        child = np.where(rng.random((pop - 1, d)) < cx, P[w[:, 1]], P[w[:, 0]])
        m = rng.random(child.shape) < mut
        child = np.clip(child + m * rng.normal(0.0, sigma, child.shape), 0.0, 1.0)
        P = np.vstack([elite, child])
        f = fit_batch(P)
    return P[f.argmin()], float(f.min())


def coop_ga(obj, theta0, row_mut, ga_cfg, seed=42):
    """
    Cooperative coevolution: at each cycle, GA on the 3K group genes (rows frozen),
    then GA block by block on the row genes (groups and other blocks frozen).
    row_mut: per-row mutation probability (higher when F_i and I_i are high).
    """
    rng = np.random.default_rng(seed)
    K3 = 3 * obj.K
    theta = theta0.copy()
    kw = dict(pop=int(ga_cfg["population_size"]), gens=int(ga_cfg["generations"]),
              cx=float(ga_cfg["crossover_prob"]), sigma=float(ga_cfg["sigma"]), k=int(ga_cfg["tournament_k"]))
    history = [float(obj.full(theta[None])[0])]
    for _ in range(int(ga_cfg["cycles"])):
        def fit_groups(G):
            full = np.repeat(theta[None], len(G), axis=0)
            full[:, :K3] = G
            return obj.full(full)
        theta[:K3], _ = _ga(fit_groups, theta[:K3], rng, mut=float(ga_cfg["mutation_rate"]), **kw)

        tif, u = decode_rowwise(theta, obj.K)
        c = obj.center(tif)
        n_blocks = int(np.ceil(obj.n / int(ga_cfg["block_size"])))
        for rows in np.array_split(rng.permutation(obj.n), n_blocks):
            rows = np.sort(rows)
            u_base = 2.0 * theta[K3:] - 1.0
            best, _ = _ga(lambda G: obj.block(rows, 2.0 * G - 1.0, u_base, c),
                          theta[K3 + rows], rng, mut=row_mut[rows], **kw)
            theta[K3 + rows] = best
        history.append(float(obj.full(theta[None])[0]))
    return theta, history


def correct_column(X, x_obs, train_mask, cfg, regressor_name="Ridge", seed=42):
    """
    Correct the whole x_obs column (NaN = missing). Uses neither the target nor any true value.
    X: features without f_max or the target; train_mask: training rows (models and groups are fitted on them).
    """
    rw = rowwise_cfg(cfg)
    X = np.asarray(X, dtype=float)
    x_obs = np.asarray(x_obs, dtype=float)
    train_mask = np.asarray(train_mask, dtype=bool)
    n = len(x_obs)

    x_hat, sigma, flagged = reference_and_uncertainty(
        X, x_obs, train_mask, regressor_name, seed=seed,
        n_folds=int(rw["n_folds"]), robust_refit=bool(rw["robust_refit"]))
    T_row, I_row, F_row, z = row_triplets(x_obs, x_hat, sigma, trust_scale=float(rw["trust_scale"]))

    n_train_obs = int(np.sum(train_mask & ~np.isnan(x_obs)))
    K = max(1, min(int(rw["n_groups"]), n_train_obs // int(rw["min_per_group"])))
    edges_q = np.quantile(x_hat[train_mask], np.linspace(0.0, 1.0, K + 1))
    groups = np.clip(np.searchsorted(edges_q[1:-1], x_hat, side="left"), 0, K - 1)

    scaler = StandardScaler().fit(X[train_mask])
    ei, ej = knn_edges(scaler.transform(X), k=int(rw["knn_k"]))
    obj = RowwiseObjective(x_obs, x_hat, sigma, T_row, groups, K, ei, ej, rw)

    # Guided initialisation: row-by-row analytical solution (Huber ~ quadratic, without kNN)
    kap = rw["kappa"]
    u0 = np.where(~np.isnan(x_obs), T_row * z / (kap * (T_row + 2.0 * rw["mu"] + 1e-12)), 0.0)
    theta0 = np.r_[np.tile([0.0, 0.5, 0.0], K), (np.clip(u0, -1.0, 1.0) + 1.0) / 2.0]
    row_mut = np.minimum(1.0, rw["ga"]["mutation_rate"] * (1.0 + 2.0 * (F_row + I_row)))

    theta, history = coop_ga(obj, theta0, row_mut, rw["ga"], seed=seed)
    tif, u = decode_rowwise(theta, K)
    c = obj.center(tif)
    x_star = c + u * kap * sigma
    half = rw["width"] * tif[groups, 1] * sigma
    return {
        "theta": theta, "n_genes": len(theta), "K": K, "tif": tif, "u": u,
        "x_hat": x_hat, "sigma": sigma, "T_row": T_row, "I_row": I_row, "F_row": F_row, "z": z,
        "groups": groups, "x_star": x_star, "lo": x_star - half, "hi": x_star + half,
        "history": history, "n_flagged_train": len(flagged), "n_edges": len(ei),
    }


def _rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2))) if len(a) else np.nan


def _auc(labels, scores):
    return float(roc_auc_score(labels, scores)) if 0 < labels.sum() < len(labels) else np.nan


def _target_rmse(df, cols, target_col, fmax_col, column, train_idx, test_idx, regressor_name, seed):
    X = df[cols].copy()
    X[fmax_col] = column
    y = df[target_col].values.astype(float)
    model = _base_estimator(regressor_name, seed=seed)
    if model is None:
        model = Ridge(random_state=seed)
    model.fit(X.iloc[train_idx], y[train_idx])
    return _rmse(y[test_idx], model.predict(X.iloc[test_idx]))


def run_level_rowwise(df, cfg, rate, regressor_name="Ridge", seed=42):
    """
    Evaluation protocol:
      a. train_test_split (test_size=0.25, random_state=seed).
      b. Controlled corruption of f_max: rate % missing, noise_rate % noisy, gross_rate % gross errors.
      c. correct_column on the whole column (3K + n genes), without true values or the target.
      d. Metrics on the TEST rows only, compared with the true f_max:
         missing, corrupted, clean (degradation), whole column, detection (AUC), PICP/MPIW.
         Baselines: regression alone (x_hat) and robust z-score (|z| > z_threshold replaced by x_hat).
      e. Downstream effect: target regressor trained on train, evaluated on test.
    """
    if isinstance(cfg, (str, Path)):
        with open(cfg, "r", encoding="utf-8") as f:
            cfg = json.load(f)
    rw = rowwise_cfg(cfg)

    df_work = df.copy().reset_index(drop=True)
    n = len(df_work)
    train_idx, test_idx = train_test_split(np.arange(n), test_size=0.25, random_state=seed)
    train_mask = np.zeros(n, dtype=bool)
    train_mask[train_idx] = True

    target_col = cfg.get("target_main", "Calories_Burned")
    fmax_col = cfg.get("feature_max_corr", "Session_Duration (hours)")
    feature_cols = [c for c in df_work.columns if c not in (fmax_col, target_col)]

    x_true = df_work[fmax_col].values.astype(float)
    rng = np.random.default_rng(seed)
    x_obs, status = inject_corruption(x_true, rng, rate, rw["noise_rate"], rw["noise_scale"],
                                      rw["gross_rate"], rw["gross_factor"])

    res = correct_column(df_work[feature_cols].values, x_obs, train_mask, cfg, regressor_name, seed)
    x_hat, x_star, z = res["x_hat"], res["x_star"], res["z"]

    x_naive = np.where(np.isnan(x_obs), x_hat, x_obs)
    x_zfix = np.where(np.abs(z) > rw["z_threshold"], x_hat, x_naive)

    te = ~train_mask
    miss = te & (status == MISSING)
    corr = te & ((status == NOISY) | (status == GROSS))
    clean = te & (status == CLEAN)
    obs_te = te & (status != MISSING)
    bad = (status[obs_te] != CLEAN).astype(int)

    all_cols = [c for c in df_work.columns if c != target_col]
    tgt = {name: _target_rmse(df_work, all_cols, target_col, fmax_col, col, train_idx, test_idx, regressor_name, seed)
           for name, col in (("true", x_true), ("naive", x_naive), ("zfix", x_zfix), ("neutro", x_star))}

    rmse_col_naive = _rmse(x_true[te], x_naive[te])
    rmse_col_neutro = _rmse(x_true[te], x_star[te])
    rate_val = int(rate) if float(rate).is_integer() else rate
    return {
        "missing_percent": rate_val,
        "regressor": regressor_name,
        "seed": seed,
        "n_rows": n,
        "n_genes": res["n_genes"],
        "K": res["K"],
        "n_test_missing": int(miss.sum()),
        "n_test_corrupt": int(corr.sum()),
        "n_test_clean": int(clean.sum()),
        "rmse_miss_reg": _rmse(x_true[miss], x_hat[miss]),
        "rmse_miss_neutro": _rmse(x_true[miss], x_star[miss]),
        "rmse_corrupt_obs": _rmse(x_true[corr], x_obs[corr]),
        "rmse_corrupt_zfix": _rmse(x_true[corr], x_zfix[corr]),
        "rmse_corrupt_neutro": _rmse(x_true[corr], x_star[corr]),
        "rmse_clean_zfix": _rmse(x_true[clean], x_zfix[clean]),
        "rmse_clean_neutro": _rmse(x_true[clean], x_star[clean]),
        "rmse_col_naive": rmse_col_naive,
        "rmse_col_zfix": _rmse(x_true[te], x_zfix[te]),
        "rmse_col_neutro": rmse_col_neutro,
        "improvement_col_pct": 100.0 * (rmse_col_naive - rmse_col_neutro) / (rmse_col_naive + 1e-12),
        "auc_detect_F": _auc(bad, res["F_row"][obs_te]),
        "auc_detect_shift": _auc(bad, np.abs(x_star - x_naive)[obs_te] / res["sigma"][obs_te]),
        "picp_miss": float(np.mean((x_true[miss] >= res["lo"][miss]) & (x_true[miss] <= res["hi"][miss]))) if miss.any() else np.nan,
        "mpiw_miss": float(np.mean(res["hi"][miss] - res["lo"][miss])) if miss.any() else np.nan,
        "rmse_target_true": tgt["true"],
        "rmse_target_naive": tgt["naive"],
        "rmse_target_zfix": tgt["zfix"],
        "rmse_target_neutro": tgt["neutro"],
        "fitness_start": res["history"][0],
        "fitness_end": res["history"][-1],
        # arrays (not saved in the summary)
        "theta": res["theta"],
        "history": res["history"],
        "cells": pd.DataFrame({
            "row": np.arange(n), "split": np.where(train_mask, "train", "test"), "status": status,
            "x_true": x_true, "x_obs": x_obs, "x_hat": x_hat, "sigma": res["sigma"],
            "T": res["T_row"], "I": res["I_row"], "F": res["F_row"], "group": res["groups"],
            "u": res["u"], "x_star": x_star, "lo": res["lo"], "hi": res["hi"],
        }),
    }
