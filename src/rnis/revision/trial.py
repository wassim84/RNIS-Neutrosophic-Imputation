"""
trial.py — un essai complet de la révision v2 : toutes les méthodes (D6–D12) et toutes les
métriques (D21) pour un (dataset, régresseur, taux, mécanisme, seed).

Différences voulues avec rnis.core.neutro_protocol.run_level :
  - régresseur réglé par GridSearchCV sur les lignes fit (D13) ;
  - mécanismes MCAR / MAR / MNAR (D14) ;
  - l'exécution intermédiaire du GA de l'étape 3, calculée puis écartée dans run_level, est supprimée
    (D18) : étape 1 (centre) -> rétrécissement CV -> étape 3 (largeur), une seule fois. Les résultats
    sont identiques à run_level (mêmes seeds) ; seul le temps baisse.
Chaque méthode est chronométrée (secondes réelles).
"""
import time
import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score

from rnis.core.neutro_protocol import (
    quantile_edges, assign_groups, decode, neutro_bounds, fitness, centre_fitness,
    fit_width_given_centre, cv_shrinkage, conformal_quantile, interval_metrics,
)
from rnis.revision import baselines as B
from rnis.revision.mechanisms import missing_mask, mar_driver
from rnis.revision.diagnostics import heterogeneity_diagnostics
from rnis.revision.regressors import tuned_regressor, make_regressor

DEFAULT = dict(K=5, val_frac=0.2, coverage=0.90, alpha=0.1, beta=1.0, gamma=0.1, lam=0.2, eta=0.01,
               ga=dict(pop=30, gens=50, cx=0.5, mut=0.02, sigma=0.1, k=3),
               fs=dict(enabled=True, ga_pop=30, ga_gen=20, cx_pb=0.7, mut_pb=0.02, alpha_penalty=0.01),
               mice_m=20, tune=True)


def ga_fit_trace(fit_fn, n_genes, pop=30, gens=50, cx=0.5, mut=0.02, sigma=0.1, k=3, seed=42):
    """Copie exacte de neutro_protocol.ga_fit (même suite aléatoire) qui renvoie aussi la meilleure fitness par génération."""
    rng = np.random.default_rng(seed)
    P = rng.random((pop, n_genes))
    f = np.array([fit_fn(ind) for ind in P])
    hist = [float(f.min())]
    for _ in range(gens):
        elite = P[f.argmin()].copy()
        t = rng.integers(0, pop, size=(pop - 1, 2, k))
        w = np.take_along_axis(t, f[t].argmin(axis=2)[..., None], axis=2)[..., 0]
        child = np.where(rng.random((pop - 1, n_genes)) < cx, P[w[:, 1]], P[w[:, 0]])
        m = rng.random(child.shape) < mut
        child = np.clip(child + m * rng.normal(0.0, sigma, child.shape), 0.0, 1.0)
        P = np.vstack([elite, child])
        f = np.array([fit_fn(ind) for ind in P])
        hist.append(float(f.min()))
    return P[f.argmin()], hist


def _point_metrics(x, p):
    rmse = float(np.sqrt(np.mean((x - p) ** 2)))
    return dict(rmse=rmse, mae=float(np.mean(np.abs(x - p))), nrmse=rmse / (np.std(x) + 1e-12),
                r2=float(r2_score(x, p)), var_ratio=float(np.var(p) / (np.var(x) + 1e-12)),
                w1=float(wasserstein_distance(x, p)))


def _decile_bias(x, p):
    d = np.clip((pd.Series(x).rank(pct=True, method="first").to_numpy() * 10).astype(int), 0, 9)
    return [float(np.mean((p - x)[d == j])) if np.any(d == j) else np.nan for j in range(10)]


def _interval_row(x, lo, hi, groups, K, cov):
    picp, mpiw, wis = interval_metrics(x, lo, hi, cov)
    inside = (x >= lo) & (x <= hi)
    pg = [float(inside[groups == k].mean()) for k in range(K) if np.any(groups == k)]
    return dict(picp=picp, picp_worst_group=float(min(pg)), mpiw=mpiw,
                nmpiw=mpiw / (np.ptp(x) + 1e-12), wis=wis)


def _dcorr(df_test, fmax, others, imputed_col):
    """|Δ corr| moyen entre f_max et chaque autre variable, vrai vs imputé (lignes de test)."""
    true_c = df_test[others].corrwith(df_test[fmax])
    imp_c = df_test[others].corrwith(pd.Series(imputed_col, index=df_test.index))
    return float(np.nanmean(np.abs(true_c - imp_c)))


def run_trial(df, target, fmax, rate, regressor, seed, mechanism="MCAR", drop=(), params=None):
    P = {**DEFAULT, **(params or {})}
    timing = {}
    t_all = time.perf_counter()
    df = df.drop(columns=[c for c in drop if c in df.columns]).reset_index(drop=True)
    df[fmax] = df[fmax].astype(float)
    feats = [c for c in df.columns if c not in (fmax, target)]
    K, cov, a_w, b_w, g_w = P["K"], P["coverage"], P["alpha"], P["beta"], P["gamma"]

    # a. séparation, b. masquage (train et test séparément)
    idx = np.arange(len(df))
    tr, te = train_test_split(idx, test_size=0.25, random_state=seed)
    rng = np.random.default_rng(seed)
    z_col = None if mechanism == "MCAR" else (mar_driver(df, fmax, target) if mechanism == "MAR" else fmax)
    def mask(rows):
        m = missing_mask(len(rows), rate, rng, mechanism, None if z_col is None else df.loc[rows, z_col].to_numpy())
        if not m.any(): m[0] = True
        if m.all(): m[0] = False
        return m
    m_tr, m_te = mask(tr), mask(te)
    tr_obs, tr_mis, te_mis = tr[~m_tr], tr[m_tr], te[m_te]
    fit, val = train_test_split(tr_obs, test_size=P["val_frac"], random_state=seed)

    X = df[feats].to_numpy(float)
    x = df[fmax].to_numpy(float)
    sc = StandardScaler().fit(X[fit])
    Xs = sc.transform(X)

    # GA-FS (sur fit uniquement)
    t0 = time.perf_counter()
    sel = np.arange(len(feats))
    if P["fs"]["enabled"]:
        from rnis.core.ga_feature_selection import run_ga_feature_selection
        fs = P["fs"]
        chrom, _ = run_ga_feature_selection(Xs[fit], x[fit], population_size=fs["ga_pop"], generations=fs["ga_gen"],
                                            cx_pb=fs["cx_pb"], mut_pb=fs["mut_pb"], alpha_penalty=fs["alpha_penalty"],
                                            random_state=seed, verbose=False)
        if chrom.sum() > 0:
            sel = np.flatnonzero(chrom)
    timing["ga_fs"] = time.perf_counter() - t0
    Xsel = Xs[:, sel]

    # Régresseur réglé (D13)
    t0 = time.perf_counter()
    if P["tune"]:
        model, best_params = tuned_regressor(regressor, Xsel[fit], x[fit], seed)
    else:
        model, best_params = make_regressor(regressor, seed).fit(Xsel[fit], x[fit]), {}
    timing["regression"] = time.perf_counter() - t0
    xh_v, xh_t = model.predict(Xsel[val]), model.predict(Xsel[te_mis])
    xv, xt = x[val], x[te_mis]

    # Groupes et diagnostics (sur V, avant calibration)
    K = max(1, min(K, len(val) // 5))
    edges = quantile_edges(xh_v, K)
    g_v, g_t = assign_groups(xh_v, edges), assign_groups(xh_t, edges)
    diag = heterogeneity_diagnostics(xh_v, xv, g_v, K)

    # Méthode neutrosophique : étape 1 (centre), rétrécissement CV, étape 3 (largeur)
    t0 = time.perf_counter()
    ga = P["ga"]
    W = (a_w, b_w, g_w)
    th1, hist1 = ga_fit_trace(lambda th: centre_fitness(th, xh_v, xv, g_v, K, W, P["eta"]), 3 * K, seed=seed, **ga)
    rho = cv_shrinkage(xh_v, xv, g_v, K, W, P["eta"], seed, ga)
    th_c = decode(th1, K).copy(); th_c[:, [0, 2]] *= rho
    obj = lambda th: fitness(th, xh_v, xv, g_v, K, target_cov=cov, lam=P["lam"], eta=P["eta"], weights=W, width_mode="winkler")
    base = th_c.copy()
    def f_I(I):
        t = base.copy(); t[:, 1] = I
        return obj(t.ravel())
    I_star, hist3 = ga_fit_trace(f_I, K, seed=seed + 1, **ga)
    tif = base.copy(); tif[:, 1] = I_star
    timing["neutro_ga"] = time.perf_counter() - t0
    c_n, lo_n, hi_n = neutro_bounds(xh_t, *tif[g_t].T, a_w, b_w, g_w)
    s_ga = a_w * tif[:, 0] - g_w * tif[:, 2]

    # D12 : forme close (étape 1) et L-BFGS-B (étape 3)
    t0 = time.perf_counter()
    lam_p = B.ridge_lambda_equiv(xh_v, xv, K, P["eta"], a_w)
    s_cf = B.closed_form_shift(xh_v, xv, g_v, K, lam_p)
    s_cf_rho = rho * s_cf
    timing["closed_form"] = time.perf_counter() - t0
    th_lb, timing["lbfgs_width"] = B.lbfgs_width(tif.ravel(), K, obj)
    _, lo_lb, hi_lb = neutro_bounds(xh_t, *decode(th_lb, K)[g_t].T, a_w, b_w, g_w)

    # D11 : scalaire avec rétrécissement
    t0 = time.perf_counter()
    rho_s, c_k = B.scalar_shrinkage(xh_v, xv, g_v, K, seed)
    p_scal = B.apply_scalar_shrinkage(xh_t, g_t, rho_s, c_k)
    timing["scalar_shrink"] = time.perf_counter() - t0

    # D6–D8 : imputeurs (toutes les variables explicatives, standardisées sur fit)
    t0 = time.perf_counter(); p_knn = B.knn_impute(Xs[fit], x[fit], Xs[te_mis]); timing["knn"] = time.perf_counter() - t0
    t0 = time.perf_counter(); p_mice, lo_mice, hi_mice = B.mice_pi(Xs[fit], x[fit], Xs[te_mis], seed, m=P["mice_m"]); timing["mice"] = time.perf_counter() - t0
    t0 = time.perf_counter(); p_mf = B.missforest(Xs[fit], x[fit], Xs[te_mis], seed); timing["missforest"] = time.perf_counter() - t0

    # Intervalles de référence
    t0 = time.perf_counter()
    q_conf = conformal_quantile(np.abs(xv - xh_v), cov)
    rel = np.abs(xv - xh_v) / (np.abs(xh_v) + 1e-12)
    q_g = np.array([conformal_quantile(rel[g_v == k], cov) if np.any(g_v == k) else conformal_quantile(rel, cov) for k in range(K)])
    lo_eq, hi_eq = B.eq_group(xh_v, xv, g_v, xh_t, g_t, K, cov)
    lo_eqw, hi_eqw = B.eq_group(xh_v, xv, g_v, xh_t, g_t, K, cov, weighted=True)
    timing["conformal_eq"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    lo_cqr, hi_cqr, _ = B.cqr(Xsel[fit], x[fit], Xsel[val], xv, Xsel[te_mis], seed, a=1 - cov)
    timing["cqr"] = time.perf_counter() - t0

    # Métriques ponctuelles
    p_cf = xh_t * (1.0 + s_cf_rho[g_t])
    points = {"mean": np.full_like(xt, x[fit].mean()), "knn": p_knn, "mice": p_mice, "missforest": p_mf,
              "regression": xh_t, "scalar_shrink": p_scal, "neutro_centre": c_n, "closed_form_centre": p_cf}
    df_te = df.loc[te]
    others = [c for c in feats if df_te[c].std() > 0]
    rows = []
    rmse_reg = float(np.sqrt(np.mean((xt - xh_t) ** 2)))
    for name, p in points.items():
        r = dict(kind="point", method=name, **_point_metrics(xt, p))
        r["delta_pct"] = 100.0 * (rmse_reg - r["rmse"]) / (rmse_reg + 1e-12)
        full = df_te[fmax].to_numpy(float).copy()
        full[np.isin(te, te_mis)] = p
        r["dcorr"] = _dcorr(df_te, fmax, others, full)
        r["decile_bias"] = _decile_bias(xt, p)
        rows.append(r)
    intervals = {"neutro": (lo_n, hi_n), "split_conformal": (xh_t - q_conf, xh_t + q_conf),
                 "group_conformal": (xh_t - q_g[g_t] * np.abs(xh_t), xh_t + q_g[g_t] * np.abs(xh_t)),
                 "eq_group": (lo_eq, hi_eq), "eq_group_weighted": (lo_eqw, hi_eqw), "cqr": (lo_cqr, hi_cqr),
                 "mice_pi": (lo_mice, hi_mice), "neutro_lbfgs": (lo_lb, hi_lb)}
    for name, (lo, hi) in intervals.items():
        rows.append(dict(kind="interval", method=name, **_interval_row(xt, lo, hi, g_t, K, cov)))

    # Aval : modèle cible (régression vs centre neutro vs scalaire), même régresseur non réglé
    t0 = time.perf_counter()
    all_feats = [c for c in df.columns if c != target]
    y = df[target].to_numpy(float)
    xh_trm = model.predict(Xsel[tr_mis])
    g_trm = assign_groups(xh_trm, edges)
    fills = {"regression": (xh_trm, xh_t),
             "neutro_centre": (neutro_bounds(xh_trm, *tif[g_trm].T, a_w, b_w, g_w)[0], c_n),
             "scalar_shrink": (B.apply_scalar_shrinkage(xh_trm, g_trm, rho_s, c_k), p_scal)}
    j_f = all_feats.index(fmax)
    A_full = df[all_feats].to_numpy(float)
    coef_full = Ridge(random_state=seed).fit(StandardScaler().fit_transform(A_full[tr]), y[tr]).coef_[j_f]
    downstream = {}
    for name, (ptr, pte) in fills.items():
        A = A_full.copy(); A[tr_mis, j_f] = ptr; A[te_mis, j_f] = pte
        mdl = make_regressor(regressor, seed).fit(A[tr], y[tr])
        downstream[name] = float(np.sqrt(np.mean((y[te] - mdl.predict(A[te])) ** 2)))
        if regressor == "Ridge":
            cb = Ridge(random_state=seed).fit(StandardScaler().fit_transform(A[tr]), y[tr]).coef_[j_f]
            downstream[name + "_coef_bias"] = float((cb - coef_full) / (abs(coef_full) + 1e-12))
    timing["downstream"] = time.perf_counter() - t0
    for r in rows:
        if r["kind"] == "point" and r["method"] in downstream:
            r["target_rmse"] = downstream[r["method"]]
            r["coef_bias_fmax"] = downstream.get(r["method"] + "_coef_bias", np.nan)

    timing["total"] = time.perf_counter() - t_all
    meta = dict(rate=rate, regressor=regressor, seed=seed, mechanism=mechanism, K=K, n_val=len(val), n_test_miss=len(te_mis),
                positive=bool((x > 0).all()), best_params=str(best_params), n_selected=len(sel),
                rho_neutro=rho, rho_scalar=rho_s, s_k_ga=s_ga.tolist(), s_k_closed=s_cf_rho.tolist(),
                abs_ds_median=float(np.median(np.abs(s_ga - s_cf_rho))), I_k=tif[:, 1].tolist(), c_k=c_k.tolist(),
                ga_hist_centre=hist1, ga_hist_width=hist3, **diag)
    meta.update({f"time_{k}": v for k, v in timing.items()})
    out = pd.DataFrame(rows)
    for k, v in meta.items():
        out[k] = [v] * len(out)
    return out
