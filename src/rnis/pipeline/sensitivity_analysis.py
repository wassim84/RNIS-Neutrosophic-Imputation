#!/usr/bin/env python3
"""
Sensitivity Analysis — Neutrosophic weighting coefficients α, β, γ
===================================================================
Purpose
-------
Demonstrate that the Neutrosophic-GA method is *robust* to the choice of
the three weighting coefficients α, β, γ that control how much the T/I/F
neutrosophic values perturb the key feature:

    f_low  = f × (1 - α·T + β·I - γ·F)
    f_high = f × (1 + α·T + β·I + γ·F)

Strategy
--------
Sweep α, β, γ independently over SWEEP_VALUES = {0.05, 0.1, 0.2, 0.5},
yielding 4³ = 64 combinations.  For each combination run a *lightweight*
version of the GA (fewer generations) on a fixed missingness level and
regressor.  Collect the best RMSE achieved and derive:

  • A **3-panel heatmap grid** (fix one coeff. at its reference value,
    show the 2-D RMSE surface for the other two).
  • A **marginal sensitivity line plot** (mean RMSE vs each coefficient,
    marginalised over the other two) with ±1 std ribbon.
  • A **boxplot** of the RMSE distribution across all 64 combos vs
    the classical baseline → proves robustness.
  • A **coefficient-of-variation (CV) heatmap** showing where results
    are most stable.

Usage
-----
    python sensitivity_analysis.py --config config.json
    python sensitivity_analysis.py --config config.json --missing 30 --regressor RandomForest --generations 20
"""

from rnis.paths import COMPARE_DIR, CONFIG_PATH, SENSITIVITY_DIR
import json
import math
import random
import argparse
import warnings
import itertools
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns

warnings.filterwarnings("ignore")

from sklearn.model_selection import cross_val_predict, KFold
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from rnis.core.neutro_protocol import neutro_bounds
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

# ─────────────────────────── helpers ────────────────────────────────────────

SWEEP_VALUES = [0.05, 0.1, 0.2, 0.5]   # values tested for each coefficient
REF_VALUE    = 0.1                       # reference / default value


def rmse(y_true, y_pred):
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def get_regressor(name, seed=42):
    table = {
        "LinearRegression": LinearRegression(),
        "Ridge":            Ridge(),
        "Lasso":            Lasso(),
        "ElasticNet":       ElasticNet(),
        "KNN":              KNeighborsRegressor(),
        "DecisionTree":     DecisionTreeRegressor(random_state=seed),
        "RandomForest":     RandomForestRegressor(n_jobs=-1, random_state=seed, n_estimators=100),
        "ExtraTrees":       ExtraTreesRegressor(n_jobs=-1, random_state=seed, n_estimators=100),
        "GradientBoosting": GradientBoostingRegressor(random_state=seed),
        "SVR":              SVR(),
        "MLP":              MLPRegressor(max_iter=500, random_state=seed),
    }
    if name == "XGBoost"  and XGBRegressor  is not None:
        return XGBRegressor(n_jobs=-1, random_state=seed)
    if name == "LightGBM" and LGBMRegressor is not None:
        return LGBMRegressor(n_jobs=-1, random_state=seed)
    if name == "CatBoost" and CatBoostRegressor is not None:
        return CatBoostRegressor(verbose=0, random_state=seed)
    return table.get(name)


def build_tif_grid(step):
    vals = np.round(np.arange(0.0, 1.0 + 1e-9, step), 6)
    return [
        (float(T), float(I), float(F))
        for T in vals for I in vals for F in vals
        if (T + I + F) > 0.0
    ]


# ───────────────────── lightweight GA ───────────────────────────────────────

def _tournament(pop, fits, k=3):
    idxs = np.random.randint(0, len(pop), k)
    best = idxs[0]
    for i in idxs:
        if fits[i] < fits[best]:
            best = i
    return pop[best]


def _crossover(p1, p2, prob=0.5):
    mask  = np.random.rand(len(p1)) < prob
    child = p1.copy()
    child[mask] = p2[mask]
    return child


def _mutate(ind, n_opts, rate=0.02):
    mask = np.random.rand(len(ind)) < rate
    if mask.any():
        ind[mask] = np.random.randint(0, n_opts, mask.sum())
    return ind


def run_ga_lightweight(
    X, y, fmax_col, fmax_values, sample_idx,
    tif_grid, alpha, beta, gamma,
    pop_size, generations, crossover_prob, mutation_rate,
    base_model, random_seed
):
    """
    Minimal GA loop (no file I/O, no DB, no plots) used exclusively for
    the sensitivity sweep.  Returns best_rmse achieved.
    """
    np.random.seed(random_seed)
    random.seed(random_seed)

    n_opts      = len(tif_grid)
    sample_size = len(sample_idx)

    def compute_fitness(individual):
        Ts  = np.array([tif_grid[i][0] for i in individual], dtype=float)
        Is  = np.array([tif_grid[i][1] for i in individual], dtype=float)
        Fs  = np.array([tif_grid[i][2] for i in individual], dtype=float)
        fsv = fmax_values[sample_idx].astype(float)
        _, f_low, f_high = neutro_bounds(fsv, Ts, Is, Fs, a=alpha, b=beta, g=gamma)

        X_low  = X.copy(); X_low.loc[sample_idx,  fmax_col] = f_low
        X_high = X.copy(); X_high.loc[sample_idx, fmax_col] = f_high

        pred = 0.5 * (base_model.predict(X_low) + base_model.predict(X_high))
        return rmse(y.values[sample_idx], pred[sample_idx])

    # initialise
    population = [np.random.randint(0, n_opts, sample_size) for _ in range(pop_size)]
    fitnesses  = np.array([compute_fitness(ind) for ind in population])
    best_idx   = int(np.argmin(fitnesses))
    best_fit   = fitnesses[best_idx]
    best_ind   = population[best_idx].copy()

    for _ in range(generations):
        new_pop  = [best_ind.copy()]              # elitism
        new_fits = [best_fit]

        while len(new_pop) < pop_size:
            p1    = _tournament(population, fitnesses)
            p2    = _tournament(population, fitnesses)
            child = _crossover(p1, p2, crossover_prob)
            child = _mutate(child, n_opts, mutation_rate)
            new_pop.append(child)

        population = new_pop
        fitnesses  = np.array([compute_fitness(ind) for ind in population])
        gi         = int(np.argmin(fitnesses))
        if fitnesses[gi] < best_fit:
            best_fit = fitnesses[gi]
            best_ind = population[gi].copy()

    return float(best_fit)


# ─────────────────────── main sensitivity function ──────────────────────────

def run_sensitivity(cfg_path, missing_percent, regressor_name, sa_generations, outdir):
    with open(cfg_path) as f:
        cfg = json.load(f)

    # ── locate the imputed CSV for the requested missingness level
    base_dir     = Path(cfg.get("outdir", str(COMPARE_DIR)))
    imputed_csv  = base_dir / f"missing_{missing_percent}" / f"best_imputed_{missing_percent}.csv"
    if not imputed_csv.exists():
        raise FileNotFoundError(
            f"Imputed dataset not found: {imputed_csv}\n"
            f"Run Phase 1 first (python phase1_imputation.py --config {cfg_path})"
        )

    target_col  = cfg["target_main"]
    fmax_col    = cfg["feature_max_corr"]
    tif_step    = float(cfg.get("tif_step", 0.2))
    pop_size    = int(cfg.get("ga", {}).get("population_size", 30))
    crossover_p = float(cfg.get("ga", {}).get("crossover_prob", 0.5))
    mut_rate    = float(cfg.get("ga", {}).get("mutation_rate", 0.02))
    sample_size = int(cfg.get("ga", {}).get("sample_size", 100))
    seed        = int(cfg.get("seed", 42))
    cv_folds    = int(cfg.get("baseline_cv_folds", 5))

    np.random.seed(seed)
    random.seed(seed)

    df = pd.read_csv(imputed_csv).reset_index(drop=True)
    n_rows = len(df)

    features = [c for c in df.columns if c != target_col]
    X        = df[features].copy()
    y        = df[target_col].copy()

    fmax_values = df[fmax_col].values.astype(float)
    tif_grid    = build_tif_grid(tif_step)

    # sample indices
    ss = min(sample_size, n_rows)
    rng = np.random.RandomState(seed)
    sample_idx = rng.choice(np.arange(n_rows), size=ss, replace=False)

    # train & evaluate baseline
    model = get_regressor(regressor_name, seed)
    if model is None:
        raise ValueError(f"Regressor '{regressor_name}' not available.")

    kf = KFold(n_splits=cv_folds, shuffle=True, random_state=seed)
    y_cv = cross_val_predict(model, X, y, cv=kf, n_jobs=-1)
    baseline_rmse = rmse(y.values[sample_idx], y_cv[sample_idx])
    print(f"Baseline RMSE (CV): {baseline_rmse:.6f}")

    model.fit(X, y)   # fit once; reused inside GA

    # ── sweep ────────────────────────────────────────────────────────────────
    combos  = list(itertools.product(SWEEP_VALUES, repeat=3))  # 64 total
    records = []
    total   = len(combos)

    print(f"\nStarting sensitivity sweep: {total} combinations × {sa_generations} GA generations")
    print(f"Regressor: {regressor_name}  |  Missingness: {missing_percent}%\n")

    for k, (a, b, g) in enumerate(combos, 1):
        print(f"  [{k:02d}/{total}] α={a}  β={b}  γ={g}", end="  →  ", flush=True)
        best_rmse_val = run_ga_lightweight(
            X=X, y=y,
            fmax_col=fmax_col,
            fmax_values=fmax_values,
            sample_idx=sample_idx,
            tif_grid=tif_grid,
            alpha=a, beta=b, gamma=g,
            pop_size=pop_size,
            generations=sa_generations,
            crossover_prob=crossover_p,
            mutation_rate=mut_rate,
            base_model=model,
            random_seed=seed
        )
        improvement = 100.0 * (baseline_rmse - best_rmse_val) / baseline_rmse
        print(f"RMSE={best_rmse_val:.6f}  Δ={improvement:+.2f}%")
        records.append({
            "alpha": a, "beta": b, "gamma": g,
            "best_rmse": best_rmse_val,
            "improvement_pct": improvement
        })

    df_sa = pd.DataFrame(records)

    # save CSV
    out_path = Path(outdir)
    out_path.mkdir(parents=True, exist_ok=True)
    csv_path = out_path / "sensitivity_results.csv"
    df_sa.to_csv(csv_path, index=False)
    print(f"\nResults saved → {csv_path}")

    # ── generate figures ─────────────────────────────────────────────────────
    _plot_all(df_sa, baseline_rmse, out_path, regressor_name, missing_percent)

    return df_sa, baseline_rmse


# ─────────────────────────────── plots ──────────────────────────────────────

def _plot_all(df_sa, baseline_rmse, out_path, regressor_name, missing_percent):
    sns.set_theme(style="whitegrid", font_scale=1.05)
    tag = f"{regressor_name} | missingness {missing_percent}%"

    _plot_heatmaps(df_sa, out_path, tag)
    _plot_marginal(df_sa, baseline_rmse, out_path, tag)
    _plot_boxplot(df_sa, baseline_rmse, out_path, tag)
    _plot_cv_heatmaps(df_sa, out_path, tag)

    print(f"\nAll sensitivity figures saved to: {out_path}/")


# ── 1. Heatmap grid (fix one coeff. at REF_VALUE) ───────────────────────────
def _plot_heatmaps(df_sa, out_path, tag):
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fix_pairs = [
        ("gamma", "alpha", "beta"),
        ("beta",  "alpha", "gamma"),
        ("alpha", "beta",  "gamma"),
    ]
    for ax, (fixed_name, row_name, col_name) in zip(axes, fix_pairs):
        sub = df_sa[df_sa[fixed_name] == REF_VALUE]
        pivot = sub.pivot_table(index=row_name, columns=col_name, values="best_rmse", aggfunc="mean")
        pivot = pivot.sort_index().sort_index(axis=1)

        im = sns.heatmap(
            pivot, ax=ax,
            cmap="RdYlGn_r", annot=True, fmt=".4f",
            linewidths=0.5, cbar_kws={"label": "Best RMSE"},
            vmin=df_sa["best_rmse"].min() * 0.98,
            vmax=df_sa["best_rmse"].max() * 1.02,
        )
        ax.set_title(f"Fixed {fixed_name}={REF_VALUE}", fontsize=11, fontweight="bold")
        ax.set_xlabel(col_name + "  (β or γ)", fontsize=10)
        ax.set_ylabel(row_name + "  (α or β)", fontsize=10)

    fig.suptitle(f"Sensitivity Heatmaps — {tag}", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    p = out_path / "sensitivity_heatmaps.png"
    plt.savefig(p, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  → {p}")


# ── 2. Marginal sensitivity lines ────────────────────────────────────────────
def _plot_marginal(df_sa, baseline_rmse, out_path, tag):
    fig, ax = plt.subplots(figsize=(9, 5))
    colors  = {"alpha": "#e63946", "beta": "#457b9d", "gamma": "#2a9d8f"}

    for coeff in ["alpha", "beta", "gamma"]:
        grp  = df_sa.groupby(coeff)["best_rmse"]
        mean = grp.mean()
        std  = grp.std()
        xs   = mean.index.values

        ax.plot(xs, mean.values, marker="o", linewidth=2.0,
                color=colors[coeff], label=f"{coeff} (mean ± 1 std)")
        ax.fill_between(xs,
                        (mean - std).values,
                        (mean + std).values,
                        alpha=0.15, color=colors[coeff])

    ax.axhline(baseline_rmse, color="black", linewidth=1.6, linestyle="--",
               label=f"Classical baseline ({baseline_rmse:.4f})")

    ax.set_xlabel("Coefficient value", fontsize=12)
    ax.set_ylabel("Best RMSE", fontsize=12)
    ax.set_xticks(SWEEP_VALUES)
    ax.set_xticklabels([str(v) for v in SWEEP_VALUES])
    ax.set_title(f"Marginal Sensitivity — {tag}", fontsize=13, fontweight="bold")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    p = out_path / "sensitivity_marginal.png"
    plt.savefig(p, dpi=150)
    plt.close()
    print(f"  → {p}")


# ── 3. Robustness boxplot ────────────────────────────────────────────────────
def _plot_boxplot(df_sa, baseline_rmse, out_path, tag):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Left: boxplot of all 64 RMSE values
    ax = axes[0]
    bp = ax.boxplot(df_sa["best_rmse"].values, patch_artist=True,
                    boxprops=dict(facecolor="#a8dadc", color="#1d3557"),
                    medianprops=dict(color="#e63946", linewidth=2))
    ax.axhline(baseline_rmse, color="darkorange", linewidth=1.6, linestyle="--",
               label=f"Baseline RMSE ({baseline_rmse:.4f})")
    ax.set_xticks([1])
    ax.set_xticklabels(["All 64\ncombinations"])
    ax.set_ylabel("Best RMSE", fontsize=12)
    ax.set_title("RMSE distribution across\nall (α,β,γ) combinations", fontsize=11,)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3, axis="y")

    # Right: improvement % distribution
    ax2 = axes[1]
    colors_imp = ["#2a9d8f" if v > 0 else "#e63946" for v in df_sa["improvement_pct"]]
    ax2.bar(range(len(df_sa)), df_sa["improvement_pct"].values,
            color=colors_imp, alpha=0.75, edgecolor="none")
    ax2.axhline(0, color="black", linewidth=1.0)
    ax2.set_xlabel("Combination index  (α, β, γ ∈ {0.05, 0.1, 0.2, 0.5})", fontsize=10)
    ax2.set_ylabel("RMSE improvement over baseline (%)", fontsize=11)
    ax2.set_title("Improvement % for every (α,β,γ) combination", fontsize=11)
    ax2.grid(True, alpha=0.3, axis="y")

    # Summary stats annotation
    pos_count = (df_sa["improvement_pct"] > 0).sum()
    ax2.text(0.02, 0.97,
             f"Positive improvement: {pos_count}/{len(df_sa)} ({100*pos_count/len(df_sa):.0f}%)\n"
             f"Mean Δ: {df_sa['improvement_pct'].mean():+.2f}%\n"
             f"Std  Δ: {df_sa['improvement_pct'].std():.2f}%",
             transform=ax2.transAxes, va="top", ha="left",
             fontsize=9, bbox=dict(boxstyle="round,pad=0.4", fc="white", alpha=0.8))

    fig.suptitle(f"Robustness Analysis — {tag}", fontsize=13, fontweight="bold")
    plt.tight_layout()
    p = out_path / "sensitivity_robustness.png"
    plt.savefig(p, dpi=150)
    plt.close()
    print(f"  → {p}")


# ── 4. Coefficient-of-Variation heatmaps ────────────────────────────────────
def _plot_cv_heatmaps(df_sa, out_path, tag):
    """Shows where the result is MOST stable (low CV = robust zone)."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fix_pairs = [
        ("gamma", "alpha", "beta"),
        ("beta",  "alpha", "gamma"),
        ("alpha", "beta",  "gamma"),
    ]
    for ax, (fixed_name, row_name, col_name) in zip(axes, fix_pairs):
        # CV aggregated over all values of the fixed parameter
        grp   = df_sa.groupby([row_name, col_name])["best_rmse"]
        cv    = (grp.std() / grp.mean() * 100).reset_index()
        cv.columns = [row_name, col_name, "cv"]
        pivot = cv.pivot(index=row_name, columns=col_name, values="cv")
        pivot = pivot.sort_index().sort_index(axis=1)

        sns.heatmap(
            pivot, ax=ax,
            cmap="YlOrRd", annot=True, fmt=".1f",
            linewidths=0.5, cbar_kws={"label": "CV (%)"},
        )
        ax.set_title(f"CV% — marginalised over {fixed_name}", fontsize=11, fontweight="bold")
        ax.set_xlabel(col_name, fontsize=10)
        ax.set_ylabel(row_name, fontsize=10)

    fig.suptitle(f"Coefficient of Variation Heatmaps — {tag}\n"
                 f"(lower CV = more robust / stable result)",
                 fontsize=12, fontweight="bold", y=1.02)
    plt.tight_layout()
    p = out_path / "sensitivity_cv_heatmaps.png"
    plt.savefig(p, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  → {p}")


# ──────────────────────────── CLI ────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Sensitivity analysis of neutrosophic coefficients α, β, γ"
    )
    parser.add_argument("--config",      default=str(CONFIG_PATH),
                        help="Path to config.json (default: config.json)")
    parser.add_argument("--missing",     type=int, default=30,
                        help="Missingness level to use, e.g. 30 for 30%% (default: 30)")
    parser.add_argument("--regressor",   default="RandomForest",
                        help="Regressor name (default: RandomForest)")
    parser.add_argument("--generations", type=int, default=20,
                        help="Number of GA generations per combo (default: 20, keep short)")
    parser.add_argument("--outdir",      default=str(SENSITIVITY_DIR),
                        help="Output directory for figures and CSV (default: sensitivity_results)")
    args = parser.parse_args()

    df_results, bl = run_sensitivity(
        cfg_path        = args.config,
        missing_percent = args.missing,
        regressor_name  = args.regressor,
        sa_generations  = args.generations,
        outdir          = args.outdir,
    )

    # Print final robustness summary
    print("\n" + "=" * 60)
    print("SENSITIVITY SUMMARY")
    print("=" * 60)
    print(f"Baseline RMSE              : {bl:.6f}")
    print(f"GA best RMSE (min)         : {df_results['best_rmse'].min():.6f}")
    print(f"GA best RMSE (max)         : {df_results['best_rmse'].max():.6f}")
    print(f"GA best RMSE (mean ± std)  : {df_results['best_rmse'].mean():.6f} ± {df_results['best_rmse'].std():.6f}")
    cv_global = df_results["best_rmse"].std() / df_results["best_rmse"].mean() * 100
    print(f"Global CV (robustness)     : {cv_global:.2f}%")
    pos = (df_results["improvement_pct"] > 0).sum()
    print(f"Combos beating baseline    : {pos} / {len(df_results)} ({100*pos/len(df_results):.0f}%)")
    print("=" * 60)
    print("\nDone.")
