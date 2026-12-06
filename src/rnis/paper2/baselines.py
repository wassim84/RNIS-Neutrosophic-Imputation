"""
baselines.py
============
Références d'imputation pour le deuxième papier (piste P3), évaluées sur EXACTEMENT les mêmes
splits et les mêmes masques que RNIS (build_scenario, même seed).

Ponctuelles (matrice complète, sans la cible pour éviter toute fuite vers le modèle aval) :
  mean, median, most_frequent   Phase 1 du projet (SimpleImputer)
  knn                           KNNImputer(k=5) sur données standardisées
  mice                          IterativeImputer(BayesianRidge), une imputation (pas de pooling de Rubin)
  missforest                    IterativeImputer(RandomForest), version scikit-learn de missForest
  gain                          EMPLACEMENT : GAIN (Yoon et al., 2018) demande PyTorch ou TensorFlow,
                                à brancher dans gain_impute()
Intervalle :
  cqr                           régression quantile conformalisée (Romano et al., 2019) calibrée sur V

Toutes les étapes apprises voient seulement les lignes du train. Ces baselines ne dépendent pas
du régresseur RNIS : elles tournent une fois par (dataset, mécanisme, taux, seed).
"""

import time
import numpy as np
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import IterativeImputer, KNNImputer, SimpleImputer
from sklearn.linear_model import BayesianRidge
from sklearn.preprocessing import StandardScaler

from rnis.core.neutro_protocol import conformal_quantile, interval_metrics
from rnis.paper2.protocol import build_scenario, _point_metrics, rate_label
from rnis.paper2.splits import holdout

POINT_METHODS = ("mean", "median", "most_frequent", "knn", "mice", "missforest", "gain")


def gain_impute(X_train, X_test, seed, **kw):
    """EMPLACEMENT GAIN. Entrées : matrices avec NaN. Sortie : X_test imputée.
    À implémenter (PyTorch) en gardant fit sur X_train seulement et random_state = seed."""
    raise NotImplementedError("GAIN : à brancher (PyTorch), voir docstring")


def _imputer(method, seed, bcfg, inner_n_jobs=1):
    if method in ("mean", "median", "most_frequent"):
        return SimpleImputer(strategy=method)
    if method == "mice":
        return IterativeImputer(estimator=BayesianRidge(), max_iter=int(bcfg.get("mice_max_iter", 10)),
                                random_state=seed)
    if method == "missforest":
        rf = RandomForestRegressor(n_estimators=int(bcfg.get("missforest_trees", 100)), random_state=seed,
                                   n_jobs=inner_n_jobs)
        return IterativeImputer(estimator=rf, max_iter=int(bcfg.get("missforest_max_iter", 5)), random_state=seed)
    raise ValueError(method)


def _matrix(df, spec, sc):
    """Matrices train / test avec NaN aux cellules masquées (simulées) et aux NA réels."""
    cols = spec.feature_columns(df, exclude=spec.masked_features) + list(spec.masked_features)
    Xtr = df.loc[sc.train_idx, cols].to_numpy(dtype=float).copy()
    Xte = df.loc[sc.test_idx, cols].to_numpy(dtype=float).copy()
    for col in spec.masked_features:
        j = cols.index(col)
        Xtr[sc.mask_tr[col], j] = np.nan
        Xte[sc.mask_te[col], j] = np.nan
    return cols, Xtr, Xte


def point_baselines(df, spec, sc, methods, seed, bcfg, inner_n_jobs=1):
    cols, Xtr, Xte = _matrix(df, spec, sc)
    truth = df.loc[sc.test_idx, cols].to_numpy(dtype=float)
    rows = []
    for m in methods:
        t0 = time.time()
        try:
            if m == "gain":
                Xhat = gain_impute(Xtr, Xte, seed, **bcfg.get("gain", {}))
            elif m == "knn":
                sc_ = StandardScaler().fit(Xtr)  # ignore les NaN
                Xhat = sc_.inverse_transform(KNNImputer(n_neighbors=int(bcfg.get("knn_k", 5)))
                                             .fit(sc_.transform(Xtr)).transform(sc_.transform(Xte)))
            else:
                Xhat = _imputer(m, seed, bcfg, inner_n_jobs).fit(Xtr).transform(Xte)
            status = "ok"
        except NotImplementedError as e:
            Xhat, status = None, f"not_implemented: {e}"
        for col in spec.masked_features:
            j = cols.index(col)
            mk = sc.mask_te[col]
            r = dict(column=col, method=m, status=status, time_s=time.time() - t0)
            if Xhat is not None and mk.sum() >= 2:
                r["rmse"], r["mae"], r["r2"] = _point_metrics(truth[mk, j], Xhat[mk, j])
            rows.append(r)
    return rows


def cqr_baseline(df, spec, sc, cfg, seed):
    """CQR : quantiles alpha/2 et 1-alpha/2 appris sur le train hors V, conformalisés sur V."""
    tc = float(cfg.get("fitness", {}).get("target_coverage", 0.9))
    a = 1.0 - tc
    xcols = spec.feature_columns(df, exclude=spec.masked_features)
    rows = []
    for col in spec.masked_features:
        t0 = time.time()
        tr_fit, v_idx = holdout(df, sc.observed_train(df, col), spec, seed, float(cfg.get("val_frac", 0.2)))
        X = lambda idx: df.loc[idx, xcols].to_numpy(dtype=float)  # HistGB gère les NaN nativement
        y_fit = df.loc[tr_fit, col].to_numpy(dtype=float)
        q = {}
        for name, lev in (("lo", a / 2), ("hi", 1 - a / 2), ("mid", 0.5)):
            q[name] = HistGradientBoostingRegressor(loss="quantile", quantile=lev, random_state=seed).fit(X(tr_fit), y_fit)
        yv = df.loc[v_idx, col].to_numpy(dtype=float)
        E = np.maximum(q["lo"].predict(X(v_idx)) - yv, yv - q["hi"].predict(X(v_idx)))
        qhat = conformal_quantile(E, tc)
        te = sc.masked_test(col)
        r = dict(column=col, method="cqr", status="ok")
        if len(te) >= 2:
            y = df.loc[te, col].to_numpy(dtype=float)
            lo, hi = q["lo"].predict(X(te)) - qhat, q["hi"].predict(X(te)) + qhat
            r["picp"], r["mpiw"], r["wis"] = interval_metrics(y, lo, hi, tc)
            r["rmse"], r["mae"], r["r2"] = _point_metrics(y, q["mid"].predict(X(te)))
        r["time_s"] = time.time() - t0
        rows.append(r)
    return rows


def run_baselines(df, spec, cfg, rate, mechanism, seed=42):
    bcfg = cfg.get("baselines", {})
    sc = build_scenario(df, spec, cfg, rate, mechanism, seed)
    inner = int(cfg.get("runtime", {}).get("inner_n_jobs", 1))
    rows = point_baselines(df, spec, sc, bcfg.get("point", list(POINT_METHODS)), seed, bcfg, inner)
    if bcfg.get("cqr", True):
        rows += cqr_baseline(df, spec, sc, cfg, seed)
    base = dict(dataset=spec.name, mechanism=mechanism, missing_percent=rate_label(rate), seed=seed,
                n_masked=len(spec.masked_features))
    return [dict(base, **r) for r in rows]
