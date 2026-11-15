"""
neutro_protocol.py
==================
Protocole strict de correction neutrosophique sans fuite de donnees (Phase 2).
Chromosome continu a 3K genes reels dans [0, 1] (un triplet (T, I, F) par groupe).
Regroupement par quantiles de grouping_score.
Fournit :
  - quantile_edges
  - assign_groups
  - decode
  - neutro_bounds
  - fitness
  - ga_fit
  - scalar_calibration
  - grouping_score
  - run_level
  - run_k_sensitivity
"""

import json
from pathlib import Path
import warnings
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score

from rnis.core.grid_search_utils import get_best_regressor

ALPHA = BETA = GAMMA = 0.1


def quantile_edges(s_val, K):
    """Bornes de K groupes de meme taille, calculees sur la validation du train."""
    return np.quantile(s_val, np.linspace(0.0, 1.0, K + 1))


def assign_groups(s, edges):
    """Groupe 0..K-1 ; les scores hors bornes vont dans le premier ou le dernier groupe."""
    K = len(edges) - 1
    return np.clip(np.searchsorted(edges[1:-1], s, side="left"), 0, K - 1)


def decode(theta, K):
    """Decodage du chromosome continu 3K genes en matrice K x 3 (colonnes T, I, F)."""
    return theta.reshape(K, 3)


def neutro_bounds(x_hat, T, I, F, a=ALPHA, b=BETA, g=GAMMA):
    """
    Calcule le centre et les bornes de l'intervalle neutrosophique.
    T et F deplacent le centre, I fixe la largeur.
    """
    center = x_hat * (1.0 + a * T - g * F)   # T et F deplacent le centre
    half = b * I * np.abs(x_hat)             # I fixe la largeur
    return center, center - half, center + half


def fitness(theta, x_hat, x_true, groups, K, target_cov=0.90, lam=1.0, eta=0.01, weights=(ALPHA, BETA, GAMMA),
            width_mode="none"):
    """
    Fonction de cout du GA :
    RMSE normalisee + terme d'intervalle + regularisation L2 sur T et F.
    width_mode = "none"    : terme d'intervalle lam * |PICP - target_cov| (version v2, sans terme de largeur).
    width_mode = "winkler" : terme d'intervalle lam * WIS / sigma (score de Winkler normalise), qui
                             penalise a la fois la largeur et les valeurs hors intervalle.
    """
    tif = decode(theta, K)
    T, I, F = tif[groups].T
    c, lo, hi = neutro_bounds(x_hat, T, I, F, *weights)
    sd = np.std(x_true) + 1e-12
    rmse = np.sqrt(np.mean((x_true - c) ** 2)) / sd
    if width_mode == "winkler":
        a = 1.0 - target_cov
        wis = np.mean((hi - lo) + (2.0 / a) * (np.maximum(lo - x_true, 0.0) + np.maximum(x_true - hi, 0.0)))
        interval_term = wis / sd
    else:
        picp = np.mean((x_true >= lo) & (x_true <= hi))
        interval_term = abs(picp - target_cov)
    return rmse + lam * interval_term + eta * np.mean(tif[:, 0] ** 2 + tif[:, 2] ** 2)


def ga_fit(fit_fn, n_genes, pop=30, gens=50, cx=0.5, mut=0.02, sigma=0.1, k=3, seed=42):
    """
    Optimisation genetique continue pour chromosome theta in [0, 1]^(3K).
    Tournoi k=3, croisement uniforme, mutation gaussienne vectorisee, elitisme de 1.
    """
    rng = np.random.default_rng(seed)
    P = rng.random((pop, n_genes))
    f = np.array([fit_fn(ind) for ind in P])
    for _ in range(gens):
        elite = P[f.argmin()].copy()
        t = rng.integers(0, pop, size=(pop - 1, 2, k))
        w = np.take_along_axis(t, f[t].argmin(axis=2)[..., None], axis=2)[..., 0]
        child = np.where(rng.random((pop - 1, n_genes)) < cx, P[w[:, 1]], P[w[:, 0]])
        m = rng.random(child.shape) < mut
        child = np.clip(child + m * rng.normal(0.0, sigma, child.shape), 0.0, 1.0)
        P = np.vstack([elite, child])
        f = np.array([fit_fn(ind) for ind in P])
    return P[f.argmin()]


def scalar_calibration(x_hat, x_true, groups, K, lo=0.9, hi=1.2):
    """
    Calibration scalaire par groupe c_k = argmin ||x_true - c_k * x_hat||^2.
    """
    num = np.bincount(groups, weights=x_true * x_hat, minlength=K)
    den = np.bincount(groups, weights=x_hat ** 2, minlength=K)
    return np.clip(np.divide(num, den, out=np.ones(K, dtype=float), where=den > 0), lo, hi)


def grouping_score(model, X, mode="imputed"):
    """
    Score servant a partitionner les observations en quantiles :
    - mode 'imputed' (par defaut) : renvoie model.predict(X), soit s_i = x_hat_i.
    - mode 'uncertainty' : ecart-type des predictions des arbres. Disponible pour RandomForest et ExtraTrees.
    """
    if mode == "imputed":
        return np.asarray(model.predict(X), dtype=float)
    elif mode == "uncertainty":
        if not hasattr(model, "estimators_"):
            raise ValueError(
                f"Le mode 'uncertainty' n'est disponible que pour les modeles possedant estimators_ (RandomForest, ExtraTrees). Recu : {type(model).__name__}"
            )
        preds = np.stack([e.predict(X) for e in model.estimators_])
        return np.std(preds, axis=0)
    else:
        raise ValueError(f"Mode de regroupement inconnu : '{mode}'")


def conformal_quantile(scores, coverage=0.90):
    """Quantile conforme split (niveau fini ceil((n+1)c)/n, methode 'higher')."""
    scores = np.asarray(scores, dtype=float)
    n = len(scores)
    if n == 0:
        return np.nan
    level = min(1.0, np.ceil((n + 1) * coverage) / n)
    return float(np.quantile(scores, level, method="higher"))


def interval_metrics(x_true, lo, hi, coverage=0.90):
    """PICP, MPIW et interval score de Winkler (alpha = 1 - coverage)."""
    a = 1.0 - coverage
    picp = float(np.mean((x_true >= lo) & (x_true <= hi)))
    mpiw = float(np.mean(hi - lo))
    wis = float(np.mean((hi - lo) + (2.0 / a) * np.maximum(lo - x_true, 0.0) + (2.0 / a) * np.maximum(x_true - hi, 0.0)))
    return picp, mpiw, wis


def centre_fitness(theta, x_hat, x_true, groups, K, weights, eta):
    """Fitness du centre seul : RMSE normalisee + L2 sur (T, F). I n'intervient pas."""
    tif = decode(theta, K)
    T, I, F = tif[groups].T
    c = x_hat * (1.0 + weights[0] * T - weights[2] * F)
    sd = np.std(x_true) + 1e-12
    return np.sqrt(np.mean((x_true - c) ** 2)) / sd + eta * np.mean(tif[:, 0] ** 2 + tif[:, 2] ** 2)


def fit_width_given_centre(theta, K, fit_objective, seed, ga_kw):
    """Etape 2 : T et F geles, le GA optimise les K degres I avec la fitness complete."""
    tif0 = decode(np.asarray(theta, dtype=float), K).copy()

    def f_I(I):
        t = tif0.copy(); t[:, 1] = I
        return fit_objective(t.ravel())

    I_star = ga_fit(f_I, n_genes=K, seed=seed + 1, **ga_kw)
    tif0[:, 1] = I_star
    return tif0.ravel()


def fit_decoupled(x_hat, x_true, groups, K, fit_objective, weights, eta, seed, ga_kw):
    """
    Variante a centre decouple (pre-declaree pour H1) :
      etape 1 : (T_k, F_k) optimises sur la seule RMSE de V (le terme de largeur ne tire plus le centre) ;
      etape 2 : I_k optimises avec la fitness complete, centre gele.
    """
    th1 = ga_fit(lambda th: centre_fitness(th, x_hat, x_true, groups, K, weights, eta), n_genes=3 * K, seed=seed, **ga_kw)
    return fit_width_given_centre(th1, K, fit_objective, seed, ga_kw)


def cv_shrinkage(x_hat, x_true, groups, K, weights, eta, seed, ga_kw, rho_grid=(0.0, 0.25, 0.5, 0.75, 1.0), n_folds=5):
    """
    Retrecissement du deplacement neutrosophique choisi par validation croisee INTERNE a V :
    pour chaque pli, (T, F) sont calibres sur les autres plis et le deplacement rho * (alpha T - gamma F)
    est evalue sur le pli tenu a l'ecart. rho = 0 rend la regression ; en cas d'egalite, le plus petit rho.
    Le test n'est jamais utilise.
    """
    from sklearn.model_selection import KFold
    rho_grid = np.asarray(rho_grid, dtype=float)
    sse = np.zeros(len(rho_grid))
    for j, (tr, te) in enumerate(KFold(n_folds, shuffle=True, random_state=seed).split(x_hat)):
        th = ga_fit(lambda t: centre_fitness(t, x_hat[tr], x_true[tr], groups[tr], K, weights, eta),
                    n_genes=3 * K, seed=seed + 10 + j, **ga_kw)
        tif = decode(th, K)
        shift = (weights[0] * tif[:, 0] - weights[2] * tif[:, 2])[groups[te]]
        pred = x_hat[te][None, :] * (1.0 + rho_grid[:, None] * shift[None, :])
        sse += np.sum((x_true[te][None, :] - pred) ** 2, axis=1)
    best = np.flatnonzero(sse <= sse.min() * (1 + 1e-12))[0]
    return float(rho_grid[best])


_FS_CACHE = {}


def run_level(df, cfg, rate, regressor_name, seed=42):
    """
    Protocole strict sans fuite de donnees (Phase 2) :
      a. train_test_split des indices (test_size=0.25, random_state=seed) AVANT toute autre operation.
      b. Masque MCAR de f_max au taux rate, separement dans le train et dans le test.
      c. Masque de validation V : 20 % des lignes OBSERVEES du train (vraie valeur connue).
      d. Ajuste StandardScaler, la selection de features et l'imputeur sur les lignes observees
         du train hors V. Les features excluent f_max ET la cible Calories_Burned.
         Impute V, calcule s_V = grouping_score(...), puis edges = quantile_edges(s_V, K)
         et g_V = assign_groups(s_V, edges).
      e. Verifie que K <= n_V // min_per_group (30). Sinon reduit K et avertit dans le log.
      f. theta_star = ga_fit(fitness sur V), n_genes=3*K, seed=seed.
         Calcule aussi c_k = scalar_calibration sur V.
      g. Gele theta_star et edges. Impute les seules lignes MANQUANTES du test,
         calcule leur score et leur groupe avec les edges geles, puis applique neutro_bounds.
      h. Seulement a ce moment, compare a la vraie f_max du test (df_original) : rmse/mae/r2
         pour regression, calibration scalaire et correction neutro, plus picp et mpiw.
         Sauvegarde tif_per_group (K x 3), shift_per_group, n_per_group et K.
    """
    if isinstance(cfg, (str, Path)):
        with open(cfg, "r") as f:
            cfg = json.load(f)

    df_work = df.copy().reset_index(drop=True)
    drop_cols = [c for c in cfg.get("drop_columns", []) if c in df_work.columns]
    if drop_cols:
        df_work = df_work.drop(columns=drop_cols)
    _fm = cfg.get("feature_max_corr", "Session_Duration (hours)")
    if _fm in df_work.columns:
        df_work[_fm] = df_work[_fm].astype(float)  # f_max entiere (ex. education.num) : evite l'erreur de dtype
    _nc = cfg.get("neutrosophic", {})
    a_w, b_w, g_w = float(_nc.get("alpha", ALPHA)), float(_nc.get("beta", BETA)), float(_nc.get("gamma", GAMMA))
    n_samples = len(df_work)
    indices = np.arange(n_samples)

    # -------------------------------------------------------------
    # a. train_test_split AVANT toute autre operation
    # -------------------------------------------------------------
    train_idx, test_idx = train_test_split(indices, test_size=0.25, random_state=seed)

    # -------------------------------------------------------------
    # b. Masque MCAR de f_max au taux rate, separement train et test
    # -------------------------------------------------------------
    rng = np.random.default_rng(seed)
    miss_prob = float(rate) / 100.0 if float(rate) >= 1.0 else float(rate)

    train_mask = rng.random(len(train_idx)) < miss_prob
    if not np.any(train_mask):
        train_mask[rng.integers(0, len(train_idx))] = True
    if np.all(train_mask):
        train_mask[rng.integers(0, len(train_idx))] = False

    test_mask = rng.random(len(test_idx)) < miss_prob
    if not np.any(test_mask):
        test_mask[rng.integers(0, len(test_idx))] = True
    if np.all(test_mask):
        test_mask[rng.integers(0, len(test_idx))] = False

    train_missing_idx = train_idx[train_mask]
    train_obs_idx = train_idx[~train_mask]

    test_missing_idx = test_idx[test_mask]
    test_obs_idx = test_idx[~test_mask]

    # -------------------------------------------------------------
    # c. Validation V : 20 % des lignes OBSERVEES du train
    # -------------------------------------------------------------
    val_frac = float(cfg.get("val_frac", 0.2))
    train_fit_idx, val_idx = train_test_split(train_obs_idx, test_size=val_frac, random_state=seed)

    # -------------------------------------------------------------
    # d. Ajuste StandardScaler, selection de features et imputeur
    #    sur les lignes observees du train hors validation.
    #    Features excluent f_max ET la cible Calories_Burned.
    # -------------------------------------------------------------
    target_col = cfg.get("target_main", "Calories_Burned")
    fmax_col = cfg.get("feature_max_corr", "Session_Duration (hours)")
    feature_cols = [c for c in df_work.columns if c != fmax_col and c != target_col]

    X_train_fit = df_work.loc[train_fit_idx, feature_cols].values.astype(float)
    y_train_fit_fmax = df_work.loc[train_fit_idx, fmax_col].values.astype(float)

    scaler = StandardScaler()
    X_train_fit_scaled = scaler.fit_transform(X_train_fit)

    fs_cfg = cfg.get("feature_selection", {})
    cache_key = (
        X_train_fit_scaled.shape,
        tuple(np.round(X_train_fit_scaled[0, :min(5, X_train_fit_scaled.shape[1])], 4)),
        float(rate),
        int(seed),
        int(fs_cfg.get("enabled", False))
    )

    if cache_key in _FS_CACHE:
        sel_feat_idx = _FS_CACHE[cache_key]
    else:
        sel_feat_idx = np.arange(len(feature_cols))
        if fs_cfg.get("enabled", False) and fs_cfg.get("method", "ga").lower() == "ga":
            try:
                from rnis.core.ga_feature_selection import run_ga_feature_selection
                best_chrom, _ = run_ga_feature_selection(
                    X_train_fit_scaled, y_train_fit_fmax,
                    population_size=int(fs_cfg.get("ga_pop", 30)),
                    generations=int(fs_cfg.get("ga_gen", 20)),
                    cx_pb=float(fs_cfg.get("cx_pb", 0.7)),
                    mut_pb=float(fs_cfg.get("mut_pb", 0.02)),
                    alpha_penalty=float(fs_cfg.get("alpha_penalty", 0.01)),
                    mandatory_idx=None,
                    random_state=seed,
                    verbose=False
                )
                selected_idx = np.where(best_chrom == 1)[0]
                if len(selected_idx) > 0:
                    sel_feat_idx = selected_idx
            except Exception:
                sel_feat_idx = np.arange(len(feature_cols))
        _FS_CACHE[cache_key] = sel_feat_idx

    X_tr_fit_sub = X_train_fit_scaled[:, sel_feat_idx]

    # Imputeur (regresseur Phase 1)
    imputer, _, _ = get_best_regressor(
        regressor_name, X_tr_fit_sub, y_train_fit_fmax,
        cv=int(cfg.get("baseline_cv_folds", 5)),
        seed=seed,
        enabled=False
    )
    if imputer is None:
        from sklearn.linear_model import Ridge
        imputer = Ridge(random_state=seed)
    imputer.fit(X_tr_fit_sub, y_train_fit_fmax)

    # Imputation sur V et calcul du score de regroupement
    X_val = df_work.loc[val_idx, feature_cols].values.astype(float)
    X_val_scaled = scaler.transform(X_val)
    X_val_sub = X_val_scaled[:, sel_feat_idx]

    x_hat_val = imputer.predict(X_val_sub)
    x_true_val = df_work.loc[val_idx, fmax_col].values.astype(float)

    grouping_cfg = cfg.get("grouping", {})
    score_mode = grouping_cfg.get("score", "imputed")
    s_val = grouping_score(imputer, X_val_sub, mode=score_mode)

    # -------------------------------------------------------------
    # e. Nombre de groupes K et verification n_V // min_per_group
    # -------------------------------------------------------------
    K = int(grouping_cfg.get("n_clusters", cfg.get("n_clusters", 5)))
    min_per_group = int(grouping_cfg.get("min_per_group", 30))
    n_V = len(val_idx)
    max_K = max(1, n_V // min_per_group)
    if K > max_K:
        warnings.warn(f"K={K} reduit a {max_K} car n_V={n_V} < K * {min_per_group}")
        K = max_K

    edges = quantile_edges(s_val, K)
    groups_val = assign_groups(s_val, edges)

    # -------------------------------------------------------------
    # f. Calibration continue des 3K genes par ga_fit et calibration scalaire
    # -------------------------------------------------------------
    fit_cfg = cfg.get("fitness", {})
    target_cov = float(fit_cfg.get("target_coverage", cfg.get("target_coverage", 0.9)))
    lam = float(fit_cfg.get("lambda", 1.0))
    eta = float(fit_cfg.get("eta", 0.01))
    width_mode = str(fit_cfg.get("width_mode", "none"))

    ga_cfg = cfg.get("ga", {})
    pop = int(ga_cfg.get("population_size", 30))
    gens = int(ga_cfg.get("generations", 50))
    cx = float(ga_cfg.get("crossover_prob", 0.5))
    mut = float(ga_cfg.get("mutation_rate", 0.02))
    sigma = float(ga_cfg.get("sigma", 0.1))
    k_tourn = int(ga_cfg.get("tournament_k", 3))

    def fit_objective(theta):
        return fitness(theta, x_hat_val, x_true_val, groups_val, K, target_cov=target_cov, lam=lam, eta=eta, weights=(a_w, b_w, g_w), width_mode=width_mode)

    centre_mode = str(fit_cfg.get("centre_mode", "joint"))
    shrink_rho = 1.0
    if centre_mode == "joint":
        theta_star = ga_fit(fit_objective, n_genes=3 * K, pop=pop, gens=gens, cx=cx, mut=mut, sigma=sigma, k=k_tourn, seed=seed)
    elif centre_mode in ("decoupled", "decoupled_cv"):
        ga_kw = dict(pop=pop, gens=gens, cx=cx, mut=mut, sigma=sigma, k=k_tourn)
        theta_star = fit_decoupled(x_hat_val, x_true_val, groups_val, K, fit_objective, (a_w, b_w, g_w), eta, seed, ga_kw)
        if centre_mode == "decoupled_cv":
            shrink_rho = cv_shrinkage(x_hat_val, x_true_val, groups_val, K, (a_w, b_w, g_w), eta, seed, ga_kw,
                                      rho_grid=fit_cfg.get("rho_grid", [0.0, 0.25, 0.5, 0.75, 1.0]),
                                      n_folds=int(fit_cfg.get("cv_folds", 5)))
            theta_star = theta_star.reshape(K, 3).copy()
            theta_star[:, [0, 2]] *= shrink_rho
            theta_star = theta_star.ravel()
            # I est re-optimise pour le centre retreci (T, F geles)
            theta_star = fit_width_given_centre(theta_star, K, fit_objective, seed, ga_kw)
    else:
        raise ValueError(f"centre_mode inconnu : {centre_mode}")
    c_k = scalar_calibration(x_hat_val, x_true_val, groups_val, K=K)

    # Baselines d'intervalle conformes calibrees sur V (memes donnees que le GA)
    q_conf = conformal_quantile(np.abs(x_true_val - x_hat_val), target_cov)
    rel_val = np.abs(x_true_val - x_hat_val) / (np.abs(x_hat_val) + 1e-12)
    q_rel_k = np.array([
        conformal_quantile(rel_val[groups_val == g], target_cov) if np.any(groups_val == g)
        else conformal_quantile(rel_val, target_cov)
        for g in range(K)
    ])

    # -------------------------------------------------------------
    # g. Gele theta_star et edges. Application aux SEULES lignes MANQUANTES du test
    # -------------------------------------------------------------
    X_test_miss = df_work.loc[test_missing_idx, feature_cols].values.astype(float)
    X_test_miss_scaled = scaler.transform(X_test_miss)
    X_test_miss_sub = X_test_miss_scaled[:, sel_feat_idx]

    x_hat_test_miss = imputer.predict(X_test_miss_sub)
    s_test_miss = grouping_score(imputer, X_test_miss_sub, mode=score_mode)
    groups_test_miss = assign_groups(s_test_miss, edges)

    tif_matrix = decode(theta_star, K)
    T_test, I_test, F_test = tif_matrix[groups_test_miss].T
    c_test, lo_test, hi_test = neutro_bounds(x_hat_test_miss, T_test, I_test, F_test, a_w, b_w, g_w)

    x_imp_reg = x_hat_test_miss
    x_imp_scalar = x_hat_test_miss * c_k[groups_test_miss]
    x_imp_neutro = c_test

    shift_per_group = a_w * tif_matrix[:, 0] - g_w * tif_matrix[:, 2]
    n_per_group = np.bincount(groups_test_miss, minlength=K)

    # -------------------------------------------------------------
    # h. Metriques d'imputation comparees a la vraie f_max du test
    # -------------------------------------------------------------
    x_true_test_miss = df_work.loc[test_missing_idx, fmax_col].values.astype(float)
    valid_test_eval = not np.all(np.isnan(x_true_test_miss))
    if valid_test_eval and not np.any(np.isnan(x_true_test_miss)):
        rmse_imp_reg = float(np.sqrt(np.mean((x_true_test_miss - x_imp_reg) ** 2)))
        mae_imp_reg = float(np.mean(np.abs(x_true_test_miss - x_imp_reg)))
        r2_imp_reg = float(r2_score(x_true_test_miss, x_imp_reg))

        rmse_imp_scalar = float(np.sqrt(np.mean((x_true_test_miss - x_imp_scalar) ** 2)))
        mae_imp_scalar = float(np.mean(np.abs(x_true_test_miss - x_imp_scalar)))
        r2_imp_scalar = float(r2_score(x_true_test_miss, x_imp_scalar))

        rmse_imp_neutro = float(np.sqrt(np.mean((x_true_test_miss - x_imp_neutro) ** 2)))
        mae_imp_neutro = float(np.mean(np.abs(x_true_test_miss - x_imp_neutro)))
        r2_imp_neutro = float(r2_score(x_true_test_miss, x_imp_neutro))

        picp_neutro, mpiw_neutro, wis_neutro = interval_metrics(x_true_test_miss, lo_test, hi_test, target_cov)
        picp_conf, mpiw_conf, wis_conf = interval_metrics(
            x_true_test_miss, x_imp_reg - q_conf, x_imp_reg + q_conf, target_cov)
        h_g = q_rel_k[groups_test_miss] * np.abs(x_imp_reg)
        picp_confg, mpiw_confg, wis_confg = interval_metrics(
            x_true_test_miss, x_imp_reg - h_g, x_imp_reg + h_g, target_cov)
    else:
        rmse_imp_reg = np.nan
        mae_imp_reg = np.nan
        r2_imp_reg = np.nan
        rmse_imp_scalar = np.nan
        mae_imp_scalar = np.nan
        r2_imp_scalar = np.nan
        rmse_imp_neutro = np.nan
        mae_imp_neutro = np.nan
        r2_imp_neutro = np.nan
        picp_neutro = np.nan
        mpiw_neutro = float(np.mean(hi_test - lo_test))
        wis_neutro = picp_conf = mpiw_conf = wis_conf = np.nan
        picp_confg = mpiw_confg = wis_confg = np.nan

    # Evaluation en aval sur la cible (Calories_Burned)
    if len(train_missing_idx) > 0:
        X_tr_miss = df_work.loc[train_missing_idx, feature_cols].values.astype(float)
        X_tr_miss_scaled = scaler.transform(X_tr_miss)
        X_tr_miss_sub = X_tr_miss_scaled[:, sel_feat_idx]

        x_hat_tr_miss = imputer.predict(X_tr_miss_sub)
        s_tr_miss = grouping_score(imputer, X_tr_miss_sub, mode=score_mode)
        groups_tr_miss = assign_groups(s_tr_miss, edges)

        fmax_train_base = df_work.loc[train_idx, fmax_col].copy()
        fmax_train_base.loc[train_missing_idx] = x_hat_tr_miss

        T_tr, I_tr, F_tr = tif_matrix[groups_tr_miss].T
        c_tr, _, _ = neutro_bounds(x_hat_tr_miss, T_tr, I_tr, F_tr, a_w, b_w, g_w)
        fmax_train_neutro = df_work.loc[train_idx, fmax_col].copy()
        fmax_train_neutro.loc[train_missing_idx] = c_tr
    else:
        fmax_train_base = df_work.loc[train_idx, fmax_col].copy()
        fmax_train_neutro = df_work.loc[train_idx, fmax_col].copy()

    fmax_test_base = df_work.loc[test_idx, fmax_col].copy()
    fmax_test_base.loc[test_missing_idx] = x_imp_reg

    fmax_test_neutro = df_work.loc[test_idx, fmax_col].copy()
    fmax_test_neutro.loc[test_missing_idx] = x_imp_neutro

    mean_tr_base = float(np.nanmean(fmax_train_base.values))
    mean_tr_neutro = float(np.nanmean(fmax_train_neutro.values))
    fmax_test_base = fmax_test_base.fillna(mean_tr_base)
    fmax_test_neutro = fmax_test_neutro.fillna(mean_tr_neutro)

    all_feat_cols = [c for c in df_work.columns if c != target_col]

    X_train_b = df_work.loc[train_idx, all_feat_cols].copy()
    X_train_b[fmax_col] = fmax_train_base.values

    X_test_b = df_work.loc[test_idx, all_feat_cols].copy()
    X_test_b[fmax_col] = fmax_test_base.values

    X_train_n = df_work.loc[train_idx, all_feat_cols].copy()
    X_train_n[fmax_col] = fmax_train_neutro.values

    X_test_n = df_work.loc[test_idx, all_feat_cols].copy()
    X_test_n[fmax_col] = fmax_test_neutro.values

    y_train_target = df_work.loc[train_idx, target_col].values.astype(float)
    y_test_target = df_work.loc[test_idx, target_col].values.astype(float)

    target_model_base, _, _ = get_best_regressor(regressor_name, X_train_b, y_train_target, seed=seed, enabled=False)
    if target_model_base is None:
        from sklearn.linear_model import Ridge
        target_model_base = Ridge(random_state=seed)
    target_model_base.fit(X_train_b, y_train_target)
    pred_target_base = target_model_base.predict(X_test_b)
    rmse_target_base = float(np.sqrt(np.mean((y_test_target - pred_target_base) ** 2)))

    target_model_neutro, _, _ = get_best_regressor(regressor_name, X_train_n, y_train_target, seed=seed, enabled=False)
    if target_model_neutro is None:
        from sklearn.linear_model import Ridge
        target_model_neutro = Ridge(random_state=seed)
    target_model_neutro.fit(X_train_n, y_train_target)
    pred_target_neutro = target_model_neutro.predict(X_test_n)
    rmse_target_neutro = float(np.sqrt(np.mean((y_test_target - pred_target_neutro) ** 2)))

    rate_val = int(rate) if float(rate).is_integer() else rate

    return {
        "missing_percent": rate_val,
        "regressor": regressor_name,
        "seed": seed,
        "baseline_rmse": rmse_imp_reg,
        "baseline_mae": mae_imp_reg,
        "baseline_r2": r2_imp_reg,
        "neutro_rmse": rmse_imp_neutro,
        "neutro_mae": mae_imp_neutro,
        "neutro_r2": r2_imp_neutro,
        "improvement_rmse": rmse_imp_reg - rmse_imp_neutro,
        "improvement_pct": 100.0 * (rmse_imp_reg - rmse_imp_neutro) / (rmse_imp_reg + 1e-12),
        "rmse_imp_reg": rmse_imp_reg,
        "mae_imp_reg": mae_imp_reg,
        "r2_imp_reg": r2_imp_reg,
        "rmse_imp_scalar": rmse_imp_scalar,
        "mae_imp_scalar": mae_imp_scalar,
        "r2_imp_scalar": r2_imp_scalar,
        "rmse_imp_neutro": rmse_imp_neutro,
        "mae_imp_neutro": mae_imp_neutro,
        "r2_imp_neutro": r2_imp_neutro,
        "picp_neutro": picp_neutro,
        "mpiw_neutro": mpiw_neutro,
        "wis_neutro": wis_neutro,
        "picp_conf": picp_conf,
        "mpiw_conf": mpiw_conf,
        "wis_conf": wis_conf,
        "picp_confg": picp_confg,
        "mpiw_confg": mpiw_confg,
        "wis_confg": wis_confg,
        "rmse_target_base": rmse_target_base,
        "rmse_target_neutro": rmse_target_neutro,
        "improvement_target_rmse": rmse_target_base - rmse_target_neutro,
        "improvement_target_pct": 100.0 * (rmse_target_base - rmse_target_neutro) / (rmse_target_base + 1e-12),
        "theta_star": theta_star,
        "best_chrom": theta_star,
        "tif_per_group": tif_matrix,
        "shift_per_group": shift_per_group,
        "n_per_group": n_per_group,
        "K": K,
        "shrink_rho": shrink_rho,
        "edges": edges,
        "c_k": c_k,
        "test_missing_idx": test_missing_idx,
        "test_obs_idx": test_obs_idx,
        "fmax_test_neutro": fmax_test_neutro,
    }


def run_k_sensitivity(df, cfg, rate, regressor_name, seed=42):
    """
    Analyse de sensibilite a K (Etape 6) :
    Pour chaque K de k_grid, coupe V en deux moities V1 et V2 (seed).
    Calibre sur V1, note la fitness sur V2.
    Le test n'est jamais utilise pour choisir K.
    """
    if isinstance(cfg, (str, Path)):
        with open(cfg, "r") as f:
            cfg = json.load(f)

    df_work = df.copy().reset_index(drop=True)
    drop_cols = [c for c in cfg.get("drop_columns", []) if c in df_work.columns]
    if drop_cols:
        df_work = df_work.drop(columns=drop_cols)
    _fm = cfg.get("feature_max_corr", "Session_Duration (hours)")
    if _fm in df_work.columns:
        df_work[_fm] = df_work[_fm].astype(float)  # f_max entiere (ex. education.num) : evite l'erreur de dtype
    _nc = cfg.get("neutrosophic", {})
    a_w, b_w, g_w = float(_nc.get("alpha", ALPHA)), float(_nc.get("beta", BETA)), float(_nc.get("gamma", GAMMA))
    indices = np.arange(len(df_work))

    train_idx, _ = train_test_split(indices, test_size=0.25, random_state=seed)

    rng = np.random.default_rng(seed)
    miss_prob = float(rate) / 100.0 if float(rate) >= 1.0 else float(rate)
    train_mask = rng.random(len(train_idx)) < miss_prob
    if not np.any(train_mask):
        train_mask[rng.integers(0, len(train_idx))] = True
    if np.all(train_mask):
        train_mask[rng.integers(0, len(train_idx))] = False

    train_obs_idx = train_idx[~train_mask]

    val_frac = float(cfg.get("val_frac", 0.2))
    train_fit_idx, val_idx = train_test_split(train_obs_idx, test_size=val_frac, random_state=seed)

    # Coupe V en deux moities V1 et V2
    v1_idx, v2_idx = train_test_split(val_idx, test_size=0.5, random_state=seed)

    target_col = cfg.get("target_main", "Calories_Burned")
    fmax_col = cfg.get("feature_max_corr", "Session_Duration (hours)")
    feature_cols = [c for c in df_work.columns if c != fmax_col and c != target_col]

    X_train_fit = df_work.loc[train_fit_idx, feature_cols].values.astype(float)
    y_train_fit_fmax = df_work.loc[train_fit_idx, fmax_col].values.astype(float)

    scaler = StandardScaler()
    X_train_fit_scaled = scaler.fit_transform(X_train_fit)

    fs_cfg = cfg.get("feature_selection", {})
    cache_key = (
        X_train_fit_scaled.shape,
        tuple(np.round(X_train_fit_scaled[0, :min(5, X_train_fit_scaled.shape[1])], 4)),
        float(rate),
        int(seed),
        int(fs_cfg.get("enabled", False))
    )

    if cache_key in _FS_CACHE:
        sel_feat_idx = _FS_CACHE[cache_key]
    else:
        sel_feat_idx = np.arange(len(feature_cols))
        if fs_cfg.get("enabled", False) and fs_cfg.get("method", "ga").lower() == "ga":
            try:
                from rnis.core.ga_feature_selection import run_ga_feature_selection
                best_chrom, _ = run_ga_feature_selection(
                    X_train_fit_scaled, y_train_fit_fmax,
                    population_size=int(fs_cfg.get("ga_pop", 30)),
                    generations=int(fs_cfg.get("ga_gen", 20)),
                    cx_pb=float(fs_cfg.get("cx_pb", 0.7)),
                    mut_pb=float(fs_cfg.get("mut_pb", 0.02)),
                    alpha_penalty=float(fs_cfg.get("alpha_penalty", 0.01)),
                    mandatory_idx=None,
                    random_state=seed,
                    verbose=False
                )
                selected_idx = np.where(best_chrom == 1)[0]
                if len(selected_idx) > 0:
                    sel_feat_idx = selected_idx
            except Exception:
                sel_feat_idx = np.arange(len(feature_cols))
        _FS_CACHE[cache_key] = sel_feat_idx

    X_tr_fit_sub = X_train_fit_scaled[:, sel_feat_idx]

    imputer, _, _ = get_best_regressor(regressor_name, X_tr_fit_sub, y_train_fit_fmax, seed=seed, enabled=False)
    if imputer is None:
        from sklearn.linear_model import Ridge
        imputer = Ridge(random_state=seed)
    imputer.fit(X_tr_fit_sub, y_train_fit_fmax)

    X_v1 = scaler.transform(df_work.loc[v1_idx, feature_cols].values.astype(float))[:, sel_feat_idx]
    x_hat_v1 = imputer.predict(X_v1)
    x_true_v1 = df_work.loc[v1_idx, fmax_col].values.astype(float)

    X_v2 = scaler.transform(df_work.loc[v2_idx, feature_cols].values.astype(float))[:, sel_feat_idx]
    x_hat_v2 = imputer.predict(X_v2)
    x_true_v2 = df_work.loc[v2_idx, fmax_col].values.astype(float)

    grouping_cfg = cfg.get("grouping", {})
    score_mode = grouping_cfg.get("score", "imputed")
    s_v1 = grouping_score(imputer, X_v1, mode=score_mode)
    s_v2 = grouping_score(imputer, X_v2, mode=score_mode)

    fit_cfg = cfg.get("fitness", {})
    target_cov = float(fit_cfg.get("target_coverage", cfg.get("target_coverage", 0.9)))
    lam = float(fit_cfg.get("lambda", 1.0))
    eta = float(fit_cfg.get("eta", 0.01))
    width_mode = str(fit_cfg.get("width_mode", "none"))

    ga_cfg = cfg.get("ga", {})
    pop = int(ga_cfg.get("population_size", 30))
    gens = int(ga_cfg.get("generations", 50))
    cx = float(ga_cfg.get("crossover_prob", 0.5))
    mut = float(ga_cfg.get("mutation_rate", 0.02))
    sigma = float(ga_cfg.get("sigma", 0.1))
    k_tourn = int(ga_cfg.get("tournament_k", 3))

    k_grid = grouping_cfg.get("k_grid", [3, 5, 8])
    results = []

    for K in k_grid:
        K = int(K)
        edges = quantile_edges(s_v1, K)
        g_v1 = assign_groups(s_v1, edges)
        g_v2 = assign_groups(s_v2, edges)

        # Calibre sur V1
        theta_star = ga_fit(
            lambda th: fitness(th, x_hat_v1, x_true_v1, g_v1, K, target_cov=target_cov, lam=lam, eta=eta, weights=(a_w, b_w, g_w), width_mode=width_mode),
            n_genes=3 * K, pop=pop, gens=gens, cx=cx, mut=mut, sigma=sigma, k=k_tourn, seed=seed
        )

        # Evalue sur V2 avec les edges et theta_star de V1
        val1_fit = float(fitness(theta_star, x_hat_v1, x_true_v1, g_v1, K, target_cov=target_cov, lam=lam, eta=eta, weights=(a_w, b_w, g_w), width_mode=width_mode))
        val2_fit = float(fitness(theta_star, x_hat_v2, x_true_v2, g_v2, K, target_cov=target_cov, lam=lam, eta=eta, weights=(a_w, b_w, g_w), width_mode=width_mode))

        tif = decode(theta_star, K)
        T_v2, I_v2, F_v2 = tif[g_v2].T
        c_v2, lo_v2, hi_v2 = neutro_bounds(x_hat_v2, T_v2, I_v2, F_v2, a_w, b_w, g_w)
        val2_rmse = float(np.sqrt(np.mean((x_true_v2 - c_v2) ** 2)))
        val2_picp = float(np.mean((x_true_v2 >= lo_v2) & (x_true_v2 <= hi_v2)))
        val2_mpiw = float(np.mean(hi_v2 - lo_v2))

        rate_val = int(rate) if float(rate).is_integer() else rate
        results.append({
            "missing_percent": rate_val,
            "regressor": regressor_name,
            "seed": seed,
            "K": K,
            "val1_fitness": val1_fit,
            "val2_fitness": val2_fit,
            "val2_rmse": val2_rmse,
            "val2_picp": val2_picp,
            "val2_mpiw": val2_mpiw
        })

    return results
