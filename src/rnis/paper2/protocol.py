"""
protocol.py
===========
Protocole du deuxième papier : généralisation de neutro_protocol.run_level (v2.6, branche
h1-decoupled-cv) sans changer la méthode.

Ce qui est repris tel quel de v2.6
  - chromosome continu à 3K gènes (T_k, I_k, F_k), groupes par quantiles du score imputé ;
  - centre découplé + rétrécissement CV (centre_mode = "decoupled_cv") et terme de Winkler ;
  - baselines conformes calibrées sur V, calibration scalaire par groupe ;
  - aucune information du test avant l'étape d'évaluation.

Ce qui est ajouté (pistes du papier v2.6 non réalisées)
  - P2  : mécanismes MCAR / MAR / MNAR (missingness.py) ;
  - P9  : plusieurs features masquées par dataset (masked_features, ex. f_max et f_max2) ;
  - P11 : valeurs manquantes réelles : jamais évaluées directement (pas de vérité terrain), mais
          imputées pour le modèle aval ; les features avec NA réels passent par une médiane apprise
          sur les lignes d'apprentissage seulement ;
  - splits groupés et chronologiques, y compris pour V et pour les folds du rétrécissement ;
  - P7  : rétrécissement CV optionnel de la calibration scalaire (comparaison équitable) ;
  - P8  : le run GA intermédiaire (I optimisé puis écrasé) est supprimé : même θ*, coût réduit.

Équivalence : pour une seule feature masquée, MCAR, split aléatoire, sans NA réel et avec
scalar_shrink = false, run_level_multi reproduit run_level (test tests/paper2/test_equivalence_v26.py).
"""

import hashlib
import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import r2_score
from sklearn.preprocessing import StandardScaler

from rnis.core.grid_search_utils import _base_estimator
from rnis.core.neutro_protocol import (ALPHA, BETA, GAMMA, assign_groups, centre_fitness, conformal_quantile,
                                       decode, fit_decoupled, fit_width_given_centre, fitness, ga_fit,
                                       grouping_score, interval_metrics, neutro_bounds, quantile_edges,
                                       scalar_calibration)
from rnis.paper2.missingness import simulate_masks
from rnis.paper2.splits import holdout, inner_folds, outer_split

_FS_CACHE = {}


# ----------------------------------------------------------------------------------------------
# Scénario partagé (mêmes splits et mêmes masques pour RNIS et pour toutes les baselines)
# ----------------------------------------------------------------------------------------------
@dataclass
class Scenario:
    train_idx: np.ndarray
    test_idx: np.ndarray
    mask_tr: dict     # colonne -> masque simulé aligné sur train_idx
    mask_te: dict     # colonne -> masque simulé aligné sur test_idx

    def observed_train(self, df, col):
        """Lignes du train où col est observée (ni NA réel, ni masquée)."""
        v = df.loc[self.train_idx, col].to_numpy(dtype=float)
        return self.train_idx[np.isfinite(v) & ~self.mask_tr[col]]

    def missing_train(self, df, col):
        v = df.loc[self.train_idx, col].to_numpy(dtype=float)
        return self.train_idx[~np.isfinite(v) | self.mask_tr[col]]

    def masked_test(self, col):
        """Lignes du test masquées par la simulation : seules lignes évaluées (vérité connue)."""
        return self.test_idx[self.mask_te[col]]

    def native_missing_test(self, df, col):
        v = df.loc[self.test_idx, col].to_numpy(dtype=float)
        return self.test_idx[~np.isfinite(v)]


def parse_rates(rate, n_cols):
    """
    Taux par colonne masquée. `rate` vaut soit un taux commun (30), soit un couple asymétrique
    « 10:20 » / (10, 20) : f_max masquée à 10 %, f_max2 à 20 %.
    """
    if isinstance(rate, str) and ":" in rate:
        rate = [float(x) for x in rate.split(":")]
    if isinstance(rate, (list, tuple)):
        if len(rate) != n_cols:
            raise ValueError(f"{len(rate)} taux pour {n_cols} colonnes masquées")
        return [float(r) for r in rate]
    return [float(rate)] * n_cols


def rate_label(rate):
    """Étiquette stockée dans missing_percent : 30 (taux commun) ou « 10:20 » (couple asymétrique)."""
    if isinstance(rate, (list, tuple)):
        return ":".join(str(int(r)) for r in rate)
    return rate


def build_scenario(df, spec, cfg, rate, mechanism, seed):
    """Split externe AVANT tout, puis masques tirés séparément sur train et test (ordre v2.6).
    Avec un couple de taux, chaque colonne reçoit le sien (même flux aléatoire, colonne par colonne)."""
    train_idx, test_idx = outer_split(df, spec, seed, float(cfg.get("test_size", 0.25)))
    rng = np.random.default_rng(seed)
    strength = float(cfg.get("missingness", {}).get("strength", 1.0))
    mask_tr, mask_te = {}, {}
    for col, r in zip(spec.masked_features, parse_rates(rate, len(spec.masked_features))):
        mask_tr.update(simulate_masks(df, train_idx, [col], mechanism, r, rng, spec.mar_driver, strength))
        mask_te.update(simulate_masks(df, test_idx, [col], mechanism, r, rng, spec.mar_driver, strength))
    return Scenario(np.asarray(train_idx), np.asarray(test_idx), mask_tr, mask_te)


# ----------------------------------------------------------------------------------------------
# Briques
# ----------------------------------------------------------------------------------------------
def make_estimator(name, seed, inner_n_jobs=1):
    """Estimateur par défaut de v2.6 (Grid Search désactivée), avec n_jobs interne borné :
    les runs sont déjà parallélisés par joblib, n_jobs=-1 surcharge le CPU."""
    est = _base_estimator(name, seed=seed)
    if est is None:
        from sklearn.linear_model import Ridge
        est = Ridge(random_state=seed)
    params = est.get_params()
    for key in ("n_jobs", "thread_count"):
        if key in params:
            est.set_params(**{key: inner_n_jobs})
    return est


def ga_feature_selection_cached(X, y, fs_cfg, seed, key):
    if not fs_cfg.get("enabled", False):
        return np.arange(X.shape[1])
    h = hashlib.blake2b(np.ascontiguousarray(X).tobytes(), digest_size=16).hexdigest()
    ck = (key, h, int(seed))
    if ck not in _FS_CACHE:
        sel = np.arange(X.shape[1])
        try:
            from rnis.core.ga_feature_selection import run_ga_feature_selection
            best, _ = run_ga_feature_selection(
                X, y, population_size=int(fs_cfg.get("ga_pop", 30)), generations=int(fs_cfg.get("ga_gen", 20)),
                cx_pb=float(fs_cfg.get("cx_pb", 0.7)), mut_pb=float(fs_cfg.get("mut_pb", 0.02)),
                alpha_penalty=float(fs_cfg.get("alpha_penalty", 0.01)), mandatory_idx=None,
                random_state=seed, verbose=False)
            s = np.flatnonzero(best == 1)
            if len(s):
                sel = s
        except Exception as e:  # même repli que v2.6, mais signalé
            warnings.warn(f"GA-FS en échec ({e!r}) : toutes les features sont gardées")
        _FS_CACHE[ck] = sel
    return _FS_CACHE[ck]


def cv_shrinkage_folds(x_hat, x_true, groups, K, weights, eta, seed, ga_kw, folds, rho_grid):
    """cv_shrinkage de v2.6 avec des folds fournis (aléatoires, groupés ou chronologiques)."""
    rho_grid = np.asarray(rho_grid, dtype=float)
    sse = np.zeros(len(rho_grid))
    for j, (tr, te) in enumerate(folds):
        th = ga_fit(lambda t: centre_fitness(t, x_hat[tr], x_true[tr], groups[tr], K, weights, eta),
                    n_genes=3 * K, seed=seed + 10 + j, **ga_kw)
        tif = decode(th, K)
        shift = (weights[0] * tif[:, 0] - weights[2] * tif[:, 2])[groups[te]]
        pred = x_hat[te][None, :] * (1.0 + rho_grid[:, None] * shift[None, :])
        sse += np.sum((x_true[te][None, :] - pred) ** 2, axis=1)
    return float(rho_grid[np.flatnonzero(sse <= sse.min() * (1 + 1e-12))[0]])


def scalar_cv_shrinkage(x_hat, x_true, groups, K, folds, rho_grid):
    """P7 : même rétrécissement pour la calibration scalaire, c_k' = 1 + rho (c_k - 1)."""
    rho_grid = np.asarray(rho_grid, dtype=float)
    sse = np.zeros(len(rho_grid))
    for tr, te in folds:
        c = scalar_calibration(x_hat[tr], x_true[tr], groups[tr], K)
        pred = x_hat[te][None, :] * (1.0 + rho_grid[:, None] * (c[groups[te]] - 1.0)[None, :])
        sse += np.sum((x_true[te][None, :] - pred) ** 2, axis=1)
    return float(rho_grid[np.flatnonzero(sse <= sse.min() * (1 + 1e-12))[0]])


def calibrate(x_hat_v, x_true_v, g_v, K, cfg, folds, seed):
    """θ* selon centre_mode ; reproduit v2.6, sans le run GA redondant si skip_redundant_ga."""
    nc = cfg.get("neutrosophic", {})
    w = (float(nc.get("alpha", ALPHA)), float(nc.get("beta", BETA)), float(nc.get("gamma", GAMMA)))
    fc = cfg.get("fitness", {})
    tc, lam, eta = float(fc.get("target_coverage", 0.9)), float(fc.get("lambda", 0.2)), float(fc.get("eta", 0.01))
    wm = str(fc.get("width_mode", "winkler"))
    g = cfg.get("ga", {})
    ga_kw = dict(pop=int(g.get("population_size", 30)), gens=int(g.get("generations", 50)),
                 cx=float(g.get("crossover_prob", 0.5)), mut=float(g.get("mutation_rate", 0.02)),
                 sigma=float(g.get("sigma", 0.1)), k=int(g.get("tournament_k", 3)))

    def obj(th):
        return fitness(th, x_hat_v, x_true_v, g_v, K, target_cov=tc, lam=lam, eta=eta, weights=w, width_mode=wm)

    mode = str(fc.get("centre_mode", "decoupled_cv"))
    rho = 1.0
    if mode == "joint":
        th = ga_fit(obj, n_genes=3 * K, seed=seed, **ga_kw)
    elif mode == "decoupled":
        th = fit_decoupled(x_hat_v, x_true_v, g_v, K, obj, w, eta, seed, ga_kw)
    elif mode == "decoupled_cv":
        if fc.get("skip_redundant_ga", True):
            th = ga_fit(lambda t: centre_fitness(t, x_hat_v, x_true_v, g_v, K, w, eta), n_genes=3 * K, seed=seed, **ga_kw)
        else:
            th = fit_decoupled(x_hat_v, x_true_v, g_v, K, obj, w, eta, seed, ga_kw)
        rho = cv_shrinkage_folds(x_hat_v, x_true_v, g_v, K, w, eta, seed, ga_kw, folds,
                                 fc.get("rho_grid", [0.0, 0.25, 0.5, 0.75, 1.0]))
        tif = decode(th, K).copy()
        tif[:, [0, 2]] *= rho
        th = fit_width_given_centre(tif.ravel(), K, obj, seed, ga_kw)
    else:
        raise ValueError(f"centre_mode inconnu : {mode}")
    return th, rho, w, tc


def _point_metrics(y, yhat):
    return (float(np.sqrt(np.mean((y - yhat) ** 2))), float(np.mean(np.abs(y - yhat))), float(r2_score(y, yhat)))


# ----------------------------------------------------------------------------------------------
# Run principal
# ----------------------------------------------------------------------------------------------
def impute_column(df, spec, cfg, sc, col, regressor_name, seed):
    """
    Imputation + calibration neutrosophique d'UNE colonne masquée, sans fuite :
    toutes les étapes apprises (médiane des NA réels, scaler, GA-FS, imputeur, groupes, θ*) ne voient
    que les lignes observées du train hors V, puis V. Le test n'est lu qu'à l'évaluation.
    """
    tr_obs = sc.observed_train(df, col)
    tr_fit, v_idx = holdout(df, tr_obs, spec, seed, float(cfg.get("val_frac", 0.2)))
    xcols = spec.feature_columns(df, exclude=spec.masked_features)

    pre = SimpleImputer(strategy="median").fit(df.loc[tr_fit, xcols].to_numpy(dtype=float))
    scaler = StandardScaler()

    def X_of(idx, fit=False):
        Z = pre.transform(df.loc[idx, xcols].to_numpy(dtype=float))
        return scaler.fit_transform(Z) if fit else scaler.transform(Z)

    X_fit = X_of(tr_fit, fit=True)
    y_fit = df.loc[tr_fit, col].to_numpy(dtype=float)
    sel = ga_feature_selection_cached(X_fit, y_fit, cfg.get("feature_selection", {}), seed,
                                      key=(spec.name, col, str(cfg.get("_mechanism")), str(cfg.get("_rate"))))
    imputer = make_estimator(regressor_name, seed, int(cfg.get("runtime", {}).get("inner_n_jobs", 1)))
    imputer.fit(X_fit[:, sel], y_fit)

    X_v = X_of(v_idx)[:, sel]
    x_hat_v = imputer.predict(X_v)
    x_true_v = df.loc[v_idx, col].to_numpy(dtype=float)
    gcfg = cfg.get("grouping", {})
    s_mode = gcfg.get("score", "imputed")
    s_v = grouping_score(imputer, X_v, mode=s_mode)
    K = int(gcfg.get("n_clusters", 5))
    max_K = max(1, len(v_idx) // int(gcfg.get("min_per_group", 30)))
    if K > max_K:
        warnings.warn(f"{spec.name}/{col} : K={K} réduit à {max_K} (n_V={len(v_idx)})")
        K = max_K
    edges = quantile_edges(s_v, K)
    g_v = assign_groups(s_v, edges)

    fc = cfg.get("fitness", {})
    n_folds = int(fc.get("cv_folds", 5))
    folds = inner_folds(df, v_idx, spec, seed, n_folds)
    theta, rho, w, tc = calibrate(x_hat_v, x_true_v, g_v, K, cfg, folds, seed)
    tif = decode(theta, K)
    c_k = scalar_calibration(x_hat_v, x_true_v, g_v, K)
    rho_scalar = 1.0
    if fc.get("scalar_shrink", False):
        rho_scalar = scalar_cv_shrinkage(x_hat_v, x_true_v, g_v, K, folds, fc.get("rho_grid", [0, .25, .5, .75, 1]))
        c_k = 1.0 + rho_scalar * (c_k - 1.0)
    q_conf = conformal_quantile(np.abs(x_true_v - x_hat_v), tc)
    rel_v = np.abs(x_true_v - x_hat_v) / (np.abs(x_hat_v) + 1e-12)
    q_rel = np.array([conformal_quantile(rel_v[g_v == k], tc) if np.any(g_v == k) else conformal_quantile(rel_v, tc)
                      for k in range(K)])

    def apply(idx):
        if len(idx) == 0:
            e = np.empty(0)
            return e, e, e, e, np.empty(0, dtype=int)
        X = X_of(idx)[:, sel]
        xh = imputer.predict(X)
        gg = assign_groups(grouping_score(imputer, X, mode=s_mode), edges)
        T, I, F = tif[gg].T
        c, lo, hi = neutro_bounds(xh, T, I, F, *w)
        return xh, c, lo, hi, gg

    # --- évaluation : seules les lignes du test masquées par la simulation (vérité connue) ---
    te_m = sc.masked_test(col)
    xh, c, lo, hi, gg = apply(te_m)
    y = df.loc[te_m, col].to_numpy(dtype=float)
    row = dict(column=col, is_fmax=col == spec.fmax, K=K, shrink_rho=rho, shrink_rho_scalar=rho_scalar,
               n_selected=int(len(sel)), n_features=int(len(xcols)), n_val=int(len(v_idx)),
               n_test_masked=int(len(te_m)), n_test_native_na=int(len(sc.native_missing_test(df, col))),
               I_mean=float(np.mean(tif[:, 1])),
               shift_absmax=float(np.max(np.abs(w[0] * tif[:, 0] - w[2] * tif[:, 2]))))
    if len(te_m) >= 2:
        for tag, est in (("reg", xh), ("scalar", xh * c_k[gg]), ("neutro", c)):
            row[f"rmse_imp_{tag}"], row[f"mae_imp_{tag}"], row[f"r2_imp_{tag}"] = _point_metrics(y, est)
        row["picp_neutro"], row["mpiw_neutro"], row["wis_neutro"] = interval_metrics(y, lo, hi, tc)
        row["picp_conf"], row["mpiw_conf"], row["wis_conf"] = interval_metrics(y, xh - q_conf, xh + q_conf, tc)
        h = q_rel[gg] * np.abs(xh)
        row["picp_confg"], row["mpiw_confg"], row["wis_confg"] = interval_metrics(y, xh - h, xh + h, tc)

    # --- valeurs pour le modèle aval : train (masquées + NA réels) et test (masquées + NA réels) ---
    fill = {}
    for part, idx in (("train", sc.missing_train(df, col)),
                      ("test", np.concatenate([te_m, sc.native_missing_test(df, col)]))):
        xh_p, c_p, _, _, _ = apply(idx)
        fill[part] = (idx, xh_p, c_p)
    return row, fill


def downstream(df, spec, sc, fills, regressor_name, seed, cfg):
    """
    Modèle aval sur la cible : mêmes features, colonnes masquées remplies soit par la régression
    (base), soit par le centre neutrosophique. NA réels restants : médiane apprise sur le train.
    """
    feat = [c for c in df.columns if c not in spec.non_feature_columns()]
    out = {}
    for tag, k in (("base", 1), ("neutro", 2)):
        Xtr = df.loc[sc.train_idx, feat].copy()
        Xte = df.loc[sc.test_idx, feat].copy()
        for col, f in fills.items():
            for X, part in ((Xtr, "train"), (Xte, "test")):
                idx, vals = f[part][0], f[part][k]
                X.loc[idx, col] = vals
        if Xtr.isna().any().any() or Xte.isna().any().any():
            med = Xtr.median()
            Xtr, Xte = Xtr.fillna(med), Xte.fillna(med)
        ytr = df.loc[sc.train_idx, spec.target].to_numpy(dtype=float)
        yte = df.loc[sc.test_idx, spec.target].to_numpy(dtype=float)
        m = make_estimator(regressor_name, seed, int(cfg.get("runtime", {}).get("inner_n_jobs", 1)))
        m.fit(Xtr.to_numpy(dtype=float), ytr)  # tableau NumPy : LightGBM refuse « : » ou « & » dans les noms
        out[f"rmse_target_{tag}"] = float(np.sqrt(np.mean((yte - m.predict(Xte.to_numpy(dtype=float))) ** 2)))
    return out


def run_level_multi(df, spec, cfg, rate, mechanism, regressor_name, seed=42):
    """
    Un run = (dataset, mécanisme, taux, régresseur, seed). Retourne une ligne par colonne masquée
    (les métriques aval, communes, sont répétées sur chaque ligne).
    """
    cfg = dict(cfg, _mechanism=mechanism, _rate=rate_label(rate))
    sc = build_scenario(df, spec, cfg, rate, mechanism, seed)
    rows, fills = [], {}
    for col, rc in zip(spec.masked_features, parse_rates(rate, len(spec.masked_features))):
        r, f = impute_column(df, spec, cfg, sc, col, regressor_name, seed)
        r["rate_col"] = rc
        rows.append(r)
        fills[col] = f
    ds = downstream(df, spec, sc, fills, regressor_name, seed, cfg) if cfg.get("downstream", True) else {}
    base = dict(dataset=spec.name, mechanism=mechanism, missing_percent=rate_label(rate), regressor=regressor_name,
                seed=seed, n_masked=len(spec.masked_features))
    return [dict(base, **r, **ds) for r in rows]
