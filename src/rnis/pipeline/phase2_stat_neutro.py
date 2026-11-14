#!/usr/bin/env python3
"""
Phase 2 — Stat+Neutro vs Regressor+Neutro Comparison
=====================================================

PURPOSE:
  Prove that applying Neutrosophic GA on top of STATISTICAL imputation
  (mean / median / most_frequent) is significantly WORSE than applying
  the same Neutrosophic GA on top of REGRESSOR imputation.

HOW IT WORKS:
  For each missingness level (10% … 70%):

  Pipeline A — "Stat + Neutro":
    1. Inject missingness into original dataset.
    2. Impute the feature using mean / median / most_frequent.
    3. Run Neutrosophic GA on the stat-imputed dataset to predict target.
    → Records: stat_baseline_rmse (just classical impute+predict)
               neutro_rmse        (stat impute + neutro GA)

  Pipeline B — "Regressor + Neutro":
    1. Load pre-computed best_imputed_{level}.csv from phase1_results.
    2. Run Neutrosophic GA on the regressor-imputed dataset.
    → Records: reg_baseline_rmse (just regressor impute+predict)
               neutro_rmse        (regressor impute + neutro GA)

  Results are saved to phase2_stat_neutro_results/:
    - comparison_summary.csv
    - plots/*.png

USAGE:
  python phase2_stat_neutro.py --config config.json
  python phase2_stat_neutro.py --config config.json --original data/Life_Style_Data_numeric.csv
"""

from rnis.paths import CONFIG_PATH, PHASE1_DIR, STAT_NEUTRO_DIR
import json
import argparse
import math
import random
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns

from sklearn.impute import SimpleImputer
from sklearn.model_selection import cross_val_predict, KFold
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from rnis.core.grid_search_utils import get_best_regressor
from rnis.core.neutro_protocol import neutro_bounds

# ---------- Optional regressor imports (same pattern as phase2_neutrosophic_ga.py) ----------
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.svm import SVR
from sklearn.neural_network import MLPRegressor

try:
    from xgboost import XGBRegressor
except ImportError:
    XGBRegressor = None

try:
    import lightgbm as lgb
    LGBMRegressor = lgb.LGBMRegressor
except ImportError:
    LGBMRegressor = None

try:
    from catboost import CatBoostRegressor
except ImportError:
    CatBoostRegressor = None

warnings.filterwarnings("ignore")

# =============================================================================
# HELPERS
# =============================================================================

def rmse(y_true, y_pred):
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def evaluate_metrics(y_true, y_pred):
    return {
        "rmse": rmse(y_true, y_pred),
        "mae":  float(mean_absolute_error(y_true, y_pred)),
        "r2":   float(r2_score(y_true, y_pred)),
    }


def get_regressor(name, seed=42):
    mapping = {
        "LinearRegression":  LinearRegression(),
        "Ridge":             Ridge(),
        "Lasso":             Lasso(),
        "ElasticNet":        ElasticNet(),
        "KNN":               KNeighborsRegressor(),
        "DecisionTree":      DecisionTreeRegressor(random_state=seed),
        "RandomForest":      RandomForestRegressor(n_estimators=100, n_jobs=-1, random_state=seed),
        "ExtraTrees":        ExtraTreesRegressor(n_estimators=100, n_jobs=-1, random_state=seed),
        "GradientBoosting":  GradientBoostingRegressor(random_state=seed),
        "SVR":               SVR(),
        "MLP":               MLPRegressor(max_iter=500, random_state=seed),
    }
    if name == "XGBoost" and XGBRegressor is not None:
        return XGBRegressor(n_jobs=-1, random_state=seed)
    if name == "LightGBM" and LGBMRegressor is not None:
        return LGBMRegressor(n_jobs=-1, random_state=seed)
    if name == "CatBoost" and CatBoostRegressor is not None:
        return CatBoostRegressor(verbose=0, random_state=seed)
    return mapping.get(name)


def inject_missing(df, feature, pct, seed=42):
    """Return (df_with_missing, idx_missing_array)."""
    rng = np.random.RandomState(seed)
    n = int(len(df) * pct / 100)
    missing_idx = rng.choice(df.index, size=n, replace=False)
    df_m = df.copy()
    df_m.loc[missing_idx, feature] = np.nan
    return df_m, missing_idx


# =============================================================================
# NEUTROSOPHIC GA
# =============================================================================

def build_tif_grid(step):
    vals = np.round(np.arange(0.0, 1.0 + 1e-9, step), 6)
    grid = [(float(T), float(I), float(F))
            for T in vals for I in vals for F in vals
            if (T + I + F) > 0.0]
    return grid


def tournament_selection(population, fitnesses, k=3):
    idxs = np.random.randint(0, len(population), size=k)
    best = idxs[np.argmin(fitnesses[idxs])]
    return population[best]


def uniform_crossover(p1, p2, prob=0.5):
    mask = np.random.rand(len(p1)) < prob
    child = p1.copy()
    child[mask] = p2[mask]
    return child


def mutate(indiv, n_options, rate=0.02):
    mask = np.random.rand(len(indiv)) < rate
    if mask.any():
        indiv[mask] = np.random.randint(0, n_options, size=mask.sum())
    return indiv


def run_neutrosophic_ga(
    X, y, fmax_col,
    cfg,
    regressor_name,
    seed=42,
):
    """
    Run the Neutrosophic GA on an already-imputed (X, y) pair.

    Returns:
        baseline_metrics  – 5-fold CV metrics using the regressor alone
        neutro_metrics    – metrics after GA-based neutrosophic treatment
    """
    alpha = float(cfg.get("neutrosophic", {}).get("alpha", 1.0))
    beta  = float(cfg.get("neutrosophic", {}).get("beta",  1.0))
    gamma = float(cfg.get("neutrosophic", {}).get("gamma", 1.0))
    tif_step       = float(cfg.get("tif_step", 0.2))
    pop_size       = int(cfg.get("ga", {}).get("population_size", 30))
    generations    = int(cfg.get("ga", {}).get("generations", 50))
    crossover_prob = float(cfg.get("ga", {}).get("crossover_prob", 0.5))
    mutation_rate  = float(cfg.get("ga", {}).get("mutation_rate", 0.02))
    sample_size    = int(cfg.get("ga", {}).get("sample_size", 100))
    cv_folds       = int(cfg.get("baseline_cv_folds", 5))
    stop_on_impr   = bool(cfg.get("ga", {}).get("stop_on_improvement", False))
    gs_cfg         = cfg.get("grid_search", {})
    gs_enabled     = bool(gs_cfg.get("enabled", False))
    gs_cv          = int(gs_cfg.get("cv", cv_folds))

    np.random.seed(seed)
    random.seed(seed)

    model, best_params, _ = get_best_regressor(regressor_name, X, y, cv=gs_cv, seed=seed, enabled=gs_enabled)
    if model is None:
        raise ValueError(f"Regressor '{regressor_name}' not available.")

    n_rows = len(X)
    X = X.reset_index(drop=True)
    y = y.reset_index(drop=True)

    # ---- Baseline: 5-fold CV ----
    kf = KFold(n_splits=cv_folds, shuffle=True, random_state=seed)
    y_cv = cross_val_predict(model, X, y, cv=kf, n_jobs=-1)
    baseline_metrics = evaluate_metrics(y.values, y_cv)

    # ---- Train final model for GA evaluations (if not refitted by GridSearchCV) ----
    if not gs_enabled:
        model.fit(X, y)

    # ---- Sample indices for GA ----
    eff_sample = min(sample_size, n_rows) if sample_size > 0 else n_rows
    rng = np.random.RandomState(seed)
    sample_idx = rng.choice(np.arange(n_rows), size=eff_sample, replace=False)

    # ---- TIF grid ----
    tif_grid = build_tif_grid(tif_step)
    n_tif = len(tif_grid)
    fmax_vals = X[fmax_col].values.astype(float)

    def evaluate_individual(indiv):
        Ts = np.array([tif_grid[i][0] for i in indiv])
        Is = np.array([tif_grid[i][1] for i in indiv])
        Fs = np.array([tif_grid[i][2] for i in indiv])
        fs = fmax_vals[sample_idx]
        _, f_low, f_high = neutro_bounds(fs, Ts, Is, Fs, a=alpha, b=beta, g=gamma)

        X_lo = X.copy(); X_hi = X.copy()
        X_lo.loc[sample_idx, fmax_col] = f_low
        X_hi.loc[sample_idx, fmax_col] = f_high

        pred = 0.5 * (model.predict(X_lo) + model.predict(X_hi))
        return evaluate_metrics(y.values[sample_idx], pred[sample_idx])

    # ---- Initialise population ----
    population = [np.random.randint(0, n_tif, size=eff_sample) for _ in range(pop_size)]
    fitnesses  = np.array([evaluate_individual(ind)["rmse"] for ind in population])

    best_idx     = int(np.argmin(fitnesses))
    best_indiv   = population[best_idx].copy()
    best_metrics = evaluate_individual(best_indiv)

    # ---- GA loop ----
    for gen in range(1, generations + 1):
        new_pop = [best_indiv.copy()]   # elitism
        while len(new_pop) < pop_size:
            p1 = tournament_selection(population, fitnesses)
            p2 = tournament_selection(population, fitnesses)
            child = uniform_crossover(p1, p2, crossover_prob)
            child = mutate(child, n_tif, mutation_rate)
            new_pop.append(child)

        population = new_pop
        fitnesses  = np.array([evaluate_individual(ind)["rmse"] for ind in population])
        gen_best   = int(np.argmin(fitnesses))

        gen_metrics = evaluate_individual(population[gen_best])
        if gen_metrics["rmse"] < best_metrics["rmse"]:
            best_indiv   = population[gen_best].copy()
            best_metrics = gen_metrics

        if stop_on_impr and best_metrics["rmse"] < baseline_metrics["rmse"]:
            break

    # ---- Final evaluation on FULL dataset using the best T/I/F ----
    counts = np.bincount(best_indiv, minlength=n_tif)
    mode_tif = int(np.argmax(counts))

    full_tif = np.full(n_rows, mode_tif, dtype=int)
    full_tif[sample_idx] = best_indiv

    Ts = np.array([tif_grid[i][0] for i in full_tif])
    Is = np.array([tif_grid[i][1] for i in full_tif])
    Fs = np.array([tif_grid[i][2] for i in full_tif])
    f_full  = fmax_vals
    _, f_low, f_high = neutro_bounds(f_full, Ts, Is, Fs, a=alpha, b=beta, g=gamma)

    X_lo_f = X.copy(); X_hi_f = X.copy()
    X_lo_f[fmax_col] = f_low
    X_hi_f[fmax_col] = f_high
    pred_full = 0.5 * (model.predict(X_lo_f) + model.predict(X_hi_f))
    neutro_metrics = evaluate_metrics(y.values, pred_full)

    return baseline_metrics, neutro_metrics


# =============================================================================
# PIPELINE A — Statistical Imputation + Neutrosophic GA
# =============================================================================

def pipeline_stat_neutro(df_original, fmax_col, target_col, missing_pct, cfg, seed=42):
    """
    For each statistical strategy (mean/median/most_frequent):
      1. Inject missingness.
      2. Stat-impute the feature.
      3. Run baseline prediction (CV) and Neutrosophic GA.
    Returns list of dicts.
    """
    stat_imputers = cfg.get("statistical_imputers", ["mean", "median", "most_frequent"])
    model_candidates = cfg.get("model_candidates", ["RandomForest"])
    rows = []

    for strategy in stat_imputers:
        print(f"  [Stat+Neutro] strategy={strategy}, missing={missing_pct}%")

        # 1. Inject missingness
        df_m, _ = inject_missing(df_original.copy(), fmax_col, missing_pct, seed)

        # 2. Statistical imputation
        imp = SimpleImputer(strategy=strategy)
        df_imp = df_m.copy()
        df_imp[[fmax_col]] = imp.fit_transform(df_imp[[fmax_col]])

        # 3. Prepare X / y
        X = df_imp.drop(columns=[target_col])
        y = df_imp[target_col]

        # 4. Run GA for each model candidate (pick best)
        best_base_rmse = np.inf
        best_neutro_rmse = np.inf
        best_base_mae = np.inf
        best_neutro_mae = np.inf
        best_base_r2 = -np.inf
        best_neutro_r2 = -np.inf
        best_model_name = None

        for model_name in model_candidates:
            try:
                base_m, neutro_m = run_neutrosophic_ga(
                    X, y, fmax_col, cfg, model_name, seed
                )
                if neutro_m["rmse"] < best_neutro_rmse:
                    best_neutro_rmse  = neutro_m["rmse"]
                    best_neutro_mae   = neutro_m["mae"]
                    best_neutro_r2    = neutro_m["r2"]
                    best_base_rmse    = base_m["rmse"]
                    best_base_mae     = base_m["mae"]
                    best_base_r2      = base_m["r2"]
                    best_model_name   = model_name
            except Exception as e:
                print(f"    [Stat+Neutro] {model_name} failed: {e}")

        if best_model_name is None:
            continue

        impr_pct = (
            100 * (best_base_rmse - best_neutro_rmse) / best_base_rmse
            if best_base_rmse > 0 else 0
        )
        rows.append({
            "missing_percent":  missing_pct,
            "pipeline":         "Stat+Neutro",
            "imputer":          strategy,
            "target_model":     best_model_name,
            "baseline_rmse":    round(best_base_rmse,   6),
            "baseline_mae":     round(best_base_mae,    6),
            "baseline_r2":      round(best_base_r2,     6),
            "neutro_rmse":      round(best_neutro_rmse, 6),
            "neutro_mae":       round(best_neutro_mae,  6),
            "neutro_r2":        round(best_neutro_r2,   6),
            "improvement_pct":  round(impr_pct,         4),
        })

        print(f"    baseline RMSE={best_base_rmse:.4f}  neutro RMSE={best_neutro_rmse:.4f}  "
              f"improve={impr_pct:.2f}%  model={best_model_name}")

    return rows


# =============================================================================
# PIPELINE B — Regressor Imputation + Neutrosophic GA
# =============================================================================

def pipeline_reg_neutro(phase1_dir, fmax_col, target_col, missing_pct, cfg, seed=42):
    """
    Load the pre-computed best regressor-imputed dataset for this level.
    Run Neutrosophic GA and record results.
    Returns list of dicts (one row per model candidate).
    """
    model_candidates = cfg.get("model_candidates", ["RandomForest"])
    imputed_csv = Path(phase1_dir) / f"missing_{missing_pct}" / f"best_imputed_{missing_pct}.csv"

    if not imputed_csv.exists():
        print(f"  [Reg+Neutro] WARNING: {imputed_csv} not found! Skipping level {missing_pct}%.")
        return []

    df_imp = pd.read_csv(imputed_csv)
    X = df_imp.drop(columns=[target_col])
    y = df_imp[target_col]

    rows = []
    best_base_rmse   = np.inf
    best_neutro_rmse = np.inf
    best_base_mae    = np.inf
    best_neutro_mae  = np.inf
    best_base_r2     = -np.inf
    best_neutro_r2   = -np.inf
    best_model_name  = None

    for model_name in model_candidates:
        print(f"  [Reg+Neutro] model={model_name}, missing={missing_pct}%")
        try:
            base_m, neutro_m = run_neutrosophic_ga(
                X, y, fmax_col, cfg, model_name, seed
            )
            if neutro_m["rmse"] < best_neutro_rmse:
                best_neutro_rmse = neutro_m["rmse"]
                best_neutro_mae  = neutro_m["mae"]
                best_neutro_r2   = neutro_m["r2"]
                best_base_rmse   = base_m["rmse"]
                best_base_mae    = base_m["mae"]
                best_base_r2     = base_m["r2"]
                best_model_name  = model_name

            print(f"    baseline RMSE={base_m['rmse']:.4f}  neutro RMSE={neutro_m['rmse']:.4f}  model={model_name}")
        except Exception as e:
            print(f"    [Reg+Neutro] {model_name} failed: {e}")

    if best_model_name is None:
        return []

    impr_pct = (
        100 * (best_base_rmse - best_neutro_rmse) / best_base_rmse
        if best_base_rmse > 0 else 0
    )
    rows.append({
        "missing_percent":  missing_pct,
        "pipeline":         "Reg+Neutro",
        "imputer":          "best_regressor",
        "target_model":     best_model_name,
        "baseline_rmse":    round(best_base_rmse,   6),
        "baseline_mae":     round(best_base_mae,    6),
        "baseline_r2":      round(best_base_r2,     6),
        "neutro_rmse":      round(best_neutro_rmse, 6),
        "neutro_mae":       round(best_neutro_mae,  6),
        "neutro_r2":        round(best_neutro_r2,   6),
        "improvement_pct":  round(impr_pct,         4),
    })
    return rows


# =============================================================================
# PLOTS
# =============================================================================

PALETTE = {
    "mean":             "#E07B54",
    "median":           "#E8B84B",
    "most_frequent":    "#C0392B",
    "Reg+Neutro":       "#2ECC71",
}

def make_plots(df_summary, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    levels = sorted(df_summary["missing_percent"].unique())

    # ── 1. Grouped bar chart: neutro_rmse per level per approach ──────────────
    approaches = ["mean", "median", "most_frequent", "Reg+Neutro"]

    def get_neutro_rmse(df, level, approach):
        if approach == "Reg+Neutro":
            sub = df[(df["missing_percent"] == level) & (df["pipeline"] == "Reg+Neutro")]
        else:
            sub = df[(df["missing_percent"] == level) & (df["imputer"] == approach)]
        return sub["neutro_rmse"].min() if len(sub) > 0 else np.nan

    fig, ax = plt.subplots(figsize=(13, 6))
    x = np.arange(len(levels))
    n_approaches = len(approaches)
    width = 0.18
    offsets = np.linspace(-(n_approaches - 1) / 2 * width, (n_approaches - 1) / 2 * width, n_approaches)

    for i, approach in enumerate(approaches):
        vals = [get_neutro_rmse(df_summary, lv, approach) for lv in levels]
        label = approach if approach != "Reg+Neutro" else "Regressor+Neutro (Ours)"
        color = PALETTE.get(approach, "#3498DB")
        bars = ax.bar(x + offsets[i], vals, width, label=label, color=color, alpha=0.87, edgecolor="white")
        for bar, val in zip(bars, vals):
            if not np.isnan(val):
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + ax.get_ylim()[1] * 0.007,
                        f"{val:.2f}", ha="center", va="bottom", fontsize=7, rotation=65)

    ax.set_xticks(x)
    ax.set_xticklabels([f"{lv}%" for lv in levels])
    ax.set_xlabel("Missingness Level", fontsize=12)
    ax.set_ylabel("RMSE (after Neutrosophic GA)", fontsize=12)
    ax.set_title("RMSE After Neutrosophic GA:\nStat Imputation vs Regressor Imputation", fontsize=14, fontweight="bold")
    ax.legend(loc="upper left", fontsize=9)
    ax.grid(axis="y", alpha=0.35)
    plt.tight_layout()
    fig.savefig(out_dir / "grouped_bar_neutro_rmse.png", dpi=150)
    plt.close(fig)
    print(f"  Saved grouped_bar_neutro_rmse.png")

    # ── 2. Line chart: baseline RMSE vs neutro RMSE across levels ────────────
    fig, axes = plt.subplots(1, 2, figsize=(15, 6), sharey=False)

    for ax, metric, label in zip(axes, ["baseline_rmse", "neutro_rmse"],
                                  ["Baseline RMSE (no Neutro)", "RMSE after Neutrosophic GA"]):
        for approach in approaches:
            vals = [get_neutro_rmse(df_summary, lv, approach) if metric == "neutro_rmse"
                    else (df_summary[(df_summary["missing_percent"] == lv) &
                                     (df_summary["imputer"] == approach)]["baseline_rmse"].min()
                          if approach != "Reg+Neutro"
                          else df_summary[(df_summary["missing_percent"] == lv) &
                                          (df_summary["pipeline"] == "Reg+Neutro")]["baseline_rmse"].min())
                    for lv in levels]
            lbl = approach if approach != "Reg+Neutro" else "Regressor+Neutro (Ours)"
            color = PALETTE.get(approach, "#3498DB")
            ls = "-" if approach == "Reg+Neutro" else "--"
            lw = 2.5 if approach == "Reg+Neutro" else 1.5
            ax.plot(levels, vals, marker="o", label=lbl, color=color, linestyle=ls, linewidth=lw)

        ax.set_xlabel("Missingness Level (%)", fontsize=11)
        ax.set_ylabel("RMSE", fontsize=11)
        ax.set_title(label, fontsize=12, fontweight="bold")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)

    plt.suptitle("Statistical vs Regressor Imputation — Before & After Neutrosophic GA", fontsize=13, y=1.02)
    plt.tight_layout()
    fig.savefig(out_dir / "line_rmse_comparison.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved line_rmse_comparison.png")

    # ── 3. Delta plot: Stat+Neutro minus Reg+Neutro (positive = stat is worse) ────
    fig, ax = plt.subplots(figsize=(12, 5))
    stat_approaches = ["mean", "median", "most_frequent"]

    for approach in stat_approaches:
        deltas = []
        for lv in levels:
            stat_rmse = get_neutro_rmse(df_summary, lv, approach)
            reg_rmse  = get_neutro_rmse(df_summary, lv, "Reg+Neutro")
            deltas.append(stat_rmse - reg_rmse if not (np.isnan(stat_rmse) or np.isnan(reg_rmse)) else np.nan)
        ax.plot(levels, deltas, marker="s", label=f"{approach} vs Reg+Neutro",
                color=PALETTE[approach], linewidth=2)

    ax.axhline(0, color="black", linewidth=1, linestyle="--", label="Break-even (Δ=0)")
    ax.fill_between(levels, 0, [max(0, d) if not np.isnan(d) else 0
                                for d in [max(0, get_neutro_rmse(df_summary, lv, "most_frequent") -
                                              get_neutro_rmse(df_summary, lv, "Reg+Neutro"))
                                          for lv in levels]],
                    alpha=0.07, color="red", label="Gap: Stat worse than Reg")

    ax.set_xlabel("Missingness Level (%)", fontsize=12)
    ax.set_ylabel("ΔRMSE  (Stat+Neutro) − (Reg+Neutro)", fontsize=12)
    ax.set_title("Excess Error: Stat Imputation + Neutro vs Regressor Imputation + Neutro\n"
                 "(Values > 0 confirm Regressor+Neutro is BETTER)", fontsize=13, fontweight="bold")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    fig.savefig(out_dir / "delta_rmse_stat_vs_reg.png", dpi=150)
    plt.close(fig)
    print(f"  Saved delta_rmse_stat_vs_reg.png")

    # ── 4. Summary heatmap ────────────────────────────────────────────────────
    pivot_data = {}
    for approach in [*stat_approaches, "Reg+Neutro"]:
        pivot_data[approach] = [get_neutro_rmse(df_summary, lv, approach) for lv in levels]

    df_heat = pd.DataFrame(pivot_data, index=[f"{lv}%" for lv in levels]).T
    fig, ax = plt.subplots(figsize=(10, 4))
    sns.heatmap(df_heat, annot=True, fmt=".3f", cmap="RdYlGn_r", ax=ax,
                linewidths=0.5, cbar_kws={"label": "RMSE (neutro)"})
    ax.set_title("RMSE Heatmap After Neutrosophic GA\n(green = better, red = worse)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Missingness Level")
    ax.set_ylabel("Imputation Method")
    plt.tight_layout()
    fig.savefig(out_dir / "heatmap_neutro_rmse.png", dpi=150)
    plt.close(fig)
    print(f"  Saved heatmap_neutro_rmse.png")


# =============================================================================
# PRINT SUMMARY TABLE
# =============================================================================

def print_summary_table(df_summary):
    print("\n" + "=" * 90)
    print("PROOF SUMMARY — Stat+Neutro vs Regressor+Neutro")
    print("=" * 90)
    levels = sorted(df_summary["missing_percent"].unique())

    for lv in levels:
        sub = df_summary[df_summary["missing_percent"] == lv]
        reg_row = sub[sub["pipeline"] == "Reg+Neutro"]
        reg_neutro_rmse = reg_row["neutro_rmse"].min() if len(reg_row) > 0 else float("nan")

        print(f"\n  Missing {lv}%:")
        print(f"  {'Imputer':<20} {'Baseline RMSE':>15} {'Neutro RMSE':>13} {'Improve%':>10} {'vs Reg+Neutro':>15}")
        print(f"  {'-'*73}")

        for _, row in sub.sort_values("neutro_rmse").iterrows():
            delta = row["neutro_rmse"] - reg_neutro_rmse
            delta_str = f"+{delta:.4f} (WORSE)" if delta > 1e-6 else f"{delta:.4f} (BETTER)"
            print(f"  {row['imputer']:<20} {row['baseline_rmse']:>15.4f} {row['neutro_rmse']:>13.4f} "
                  f"{row['improvement_pct']:>9.2f}%  {delta_str:>15}")

    print("\n" + "=" * 90)
    # Overall verdict
    stat_rows = df_summary[df_summary["pipeline"] == "Stat+Neutro"]
    reg_rows  = df_summary[df_summary["pipeline"] == "Reg+Neutro"]
    if len(stat_rows) > 0 and len(reg_rows) > 0:
        avg_stat = stat_rows["neutro_rmse"].mean()
        avg_reg  = reg_rows["neutro_rmse"].mean()
        print(f"\n  Average Neutro RMSE — Stat+Neutro : {avg_stat:.4f}")
        print(f"  Average Neutro RMSE — Reg+Neutro  : {avg_reg:.4f}")
        pct_worse = 100 * (avg_stat - avg_reg) / avg_reg if avg_reg > 0 else 0
        verdict = "CONFIRMED ✓" if avg_stat > avg_reg else "NOT CONFIRMED — check data"
        print(f"\n  VERDICT: Stat+Neutro is {pct_worse:.1f}% WORSE than Reg+Neutro — {verdict}")
    print("=" * 90 + "\n")


# =============================================================================
# MAIN
# =============================================================================

def main(config_file, phase1_dir=None):
    with open(config_file) as f:
        cfg = json.load(f)

    dataset_path = cfg["dataset_path"]
    target_col   = cfg["target_main"]
    fmax_col     = cfg["feature_max_corr"]
    seed         = int(cfg.get("seed", 42))

    miss_cfg = cfg["missingness"]
    levels   = list(range(int(miss_cfg["start"]), int(miss_cfg["end"]) + 1, int(miss_cfg["step"])))

    if phase1_dir is None:
        phase1_dir = str(PHASE1_DIR)

    out_root  = STAT_NEUTRO_DIR
    plots_dir = out_root / "plots"
    out_root.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)

    print(f"\nLoading original dataset: {dataset_path}")
    df_original = pd.read_csv(dataset_path)

    all_rows = []
    t_total = time.time()

    for level in levels:
        print(f"\n{'='*80}")
        print(f"Processing missingness level: {level}%")
        print(f"{'='*80}")

        t_level = time.time()

        # Pipeline A — Statistical + Neutrosophic
        rows_a = pipeline_stat_neutro(
            df_original, fmax_col, target_col, level, cfg, seed
        )
        all_rows.extend(rows_a)

        # Pipeline B — Regressor + Neutrosophic
        rows_b = pipeline_reg_neutro(
            phase1_dir, fmax_col, target_col, level, cfg, seed
        )
        all_rows.extend(rows_b)

        print(f"  Level {level}% done in {time.time() - t_level:.1f}s")

    print(f"\nAll levels done in {time.time() - t_total:.1f}s total.")

    if not all_rows:
        print("No results were collected. Exiting.")
        return

    df_summary = pd.DataFrame(all_rows)
    csv_path   = out_root / "comparison_summary.csv"
    df_summary.to_csv(csv_path, index=False)
    print(f"\nResults saved to: {csv_path}")

    print_summary_table(df_summary)

    print("Generating plots …")
    make_plots(df_summary, plots_dir)
    print(f"Plots saved to: {plots_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Phase 2 Stat+Neutro vs Reg+Neutro proof script"
    )
    parser.add_argument("--config",     default=str(CONFIG_PATH),     help="Path to config.json")
    parser.add_argument("--phase1_dir", default=str(PHASE1_DIR),  help="Directory with Phase 1 results")
    args = parser.parse_args()
    main(args.config, args.phase1_dir)
