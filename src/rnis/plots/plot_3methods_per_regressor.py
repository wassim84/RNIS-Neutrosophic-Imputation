#!/usr/bin/env python3
"""
plot_3methods_per_regressor.py
------------------------------
Generates detailed RMSE curves and comparisons for EACH regressor across missingness levels (10% to 70%):
  1. Baseline (Statistique - Mean Imputation)
  2. Classical regressor (Phase 1 regressor imputation)
  3. GA + Neutrosophique (Phase 2 Neutrosophic GA Optimization)

Outputs:
  - results/plots/per_regressor_grid_comparison.png (Grid with all 14 regressors)
  - results/plots/per_regressor/*.png (Individual high-res plots for each regressor)
  - results/plots/per_regressor_3methods_summary.csv (Detailed aggregated metrics table)
"""

from rnis.paths import COMPARE_DIR, CONFIG_PATH, PHASE1_DIR, PLOTS_DIR
import json
import warnings
warnings.filterwarnings("ignore")
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.impute import SimpleImputer
from sklearn.model_selection import cross_val_predict, KFold
from sklearn.metrics import mean_squared_error

from rnis.core.grid_search_utils import get_best_regressor
from rnis.pipeline.phase1_imputation import inject_missing, rmse

def compute_stat_baseline(df, fmax_col, target_col, levels, regressors, seed=42, cv_folds=5):
    """
    Computes baseline RMSE when the missing feature is imputed using Statistical (Mean) imputation,
    for each regressor across all missingness levels.
    """
    X_full = df.drop(columns=[target_col])
    y_full = df[target_col]
    
    stat_rows = []
    print("Computing Statistical (Mean) Baseline for all regressors...")
    
    for level in levels:
        print(f"  -> Missingness {level}%...")
        X_missing, missing_idx = inject_missing(X_full, fmax_col, level, random_state=seed)
        
        # Mean Imputation
        imp = SimpleImputer(strategy="mean")
        X_stat = X_missing.copy()
        X_stat[[fmax_col]] = imp.fit_transform(X_stat[[fmax_col]])
        
        # One-hot encode any categoricals if present
        X_proc = pd.get_dummies(X_stat, drop_first=False)
        
        kf = KFold(n_splits=cv_folds, shuffle=True, random_state=seed)
        
        for rname in regressors:
            try:
                model, _, _ = get_best_regressor(rname, X_proc, y_full, cv=cv_folds, seed=seed, enabled=False)
                if model is None:
                    continue
                y_pred = cross_val_predict(model, X_proc, y_full, cv=kf, n_jobs=-1)
                score = rmse(y_full, y_pred)
                stat_rows.append({
                    "missing_percent": level,
                    "regressor": rname,
                    "stat_baseline_rmse": score
                })
            except Exception as e:
                print(f"    Warning: {rname} failed on stat baseline ({e})")
                
    return pd.DataFrame(stat_rows)


def main():
    # 1. Load config and datasets
    with open(CONFIG_PATH) as f:
        cfg = json.load(f)
        
    dataset_path = cfg["dataset_path"]
    fmax_col = cfg["feature_max_corr"]
    target_col = cfg["target_main"]
    seed = int(cfg.get("seed", 42))
    cv_folds = int(cfg.get("baseline_cv_folds", 5))
    
    df_original = pd.read_csv(dataset_path)
    
    # 2. Load Phase 2 GA results
    ga_summary_path = COMPARE_DIR / "ga_all_levels_summary.csv"
    if not ga_summary_path.exists():
        raise FileNotFoundError(f"{ga_summary_path} not found. Please run phase 2 first.")
        
    df_ga = pd.read_csv(ga_summary_path)
    if "seed" in df_ga.columns:
        df_ga = df_ga.groupby(["missing_percent", "regressor"], as_index=False).mean(numeric_only=True)
    
    levels = sorted(df_ga["missing_percent"].unique())
    regressors = sorted(df_ga["regressor"].unique())
    
    out_dir = PLOTS_DIR
    per_reg_dir = out_dir / "per_regressor"
    out_dir.mkdir(parents=True, exist_ok=True)
    per_reg_dir.mkdir(parents=True, exist_ok=True)
    
    summary_csv = out_dir / "per_regressor_3methods_summary.csv"
    p1_res = (PHASE1_DIR / "imputation_results.csv")
    # Reuse the cached summary only if it is newer than its inputs
    inputs_mtime = max(p.stat().st_mtime for p in (ga_summary_path, p1_res) if p.exists())
    if summary_csv.exists() and summary_csv.stat().st_mtime >= inputs_mtime:
        print(f"Loading pre-computed 3-methods summary from: {summary_csv}")
        df_merged = pd.read_csv(summary_csv)
    else:
        if p1_res.exists():
            df_p1 = pd.read_csv(p1_res)
            stat_mean = df_p1[df_p1["imputer_name"] == "mean"][["missing_percent", "rmse"]].drop_duplicates("missing_percent").rename(columns={"rmse": "stat_baseline_rmse"})
            df_merged = pd.merge(df_ga, stat_mean, on="missing_percent", how="left")
        else:
            df_stat = compute_stat_baseline(df_original, fmax_col, target_col, levels, regressors, seed=seed, cv_folds=cv_folds)
            df_merged = pd.merge(df_ga, df_stat, on=["missing_percent", "regressor"], how="left")
        
        # Calculate improvements
        df_merged["gain_vs_stat_pct"] = 100 * (df_merged["stat_baseline_rmse"] - df_merged["neutro_rmse"]) / (df_merged["stat_baseline_rmse"] + 1e-12)
        df_merged["gain_vs_reg_pct"] = 100 * (df_merged["baseline_rmse"] - df_merged["neutro_rmse"]) / (df_merged["baseline_rmse"] + 1e-12)
        
        df_merged.to_csv(summary_csv, index=False)
        print(f"\nSaved combined 3-methods summary to: {summary_csv}")
    
    # 5. Plot INDIVIDUAL curves for EACH regressor
    print("\nGenerating individual curves for each regressor...")
    for rname in regressors:
        sub = df_merged[df_merged["regressor"] == rname].sort_values("missing_percent")
        if len(sub) == 0:
            continue
            
        fig, ax = plt.subplots(figsize=(9, 5.5))
        
        x = sub["missing_percent"].values
        y_stat = sub["stat_baseline_rmse"].values
        y_reg = sub["baseline_rmse"].values
        y_neutro = sub["neutro_rmse"].values
        
        # Detect if stat baseline is a massive outlier (> 10x the others)
        max_useful = max(np.nanmax(y_reg), np.nanmax(y_neutro))
        stat_is_outlier = np.nanmax(y_stat) > 10 * max_useful if max_useful > 0 else False
        
        if stat_is_outlier:
            # Use log scale — all values must be > 0
            y_stat_plot  = np.where(y_stat > 0, y_stat, 1e-9)
            y_reg_plot   = np.where(y_reg > 0, y_reg, 1e-9)
            y_neutro_plot = np.where(y_neutro > 0, y_neutro, 1e-9)
            ax.set_yscale("log")
            scale_note = "   [Log scale - Stat. baseline out of range]"
        else:
            y_stat_plot  = y_stat
            y_reg_plot   = y_reg
            y_neutro_plot = y_neutro
            scale_note = ""
        
        # Plot curves
        ax.plot(x, y_stat_plot, marker='^', linestyle=':', color='#E74C3C', linewidth=2, markersize=7, label='1. Baseline (Statistical - Mean)')
        ax.plot(x, y_reg_plot, marker='s', linestyle='--', color='#2980B9', linewidth=2, markersize=7, label='2. Classical Regressor (Regression Imputation)')
        ax.plot(x, y_neutro_plot, marker='o', linestyle='-', color='#27AE60', linewidth=2.5, markersize=8, label='3. GA + Neutrosophic (Proposed)')
        
        # Fill improvement area
        ax.fill_between(x, y_reg_plot, y_neutro_plot, where=(y_neutro_plot < y_reg_plot), color='#2ECC71', alpha=0.18, label='Neutrosophic Gain')
        
        avg_gain = sub['gain_vs_reg_pct'].mean()
        
        ax.set_xlabel("Missing Data Rate (%)", fontsize=12, fontweight='bold')
        ax.set_ylabel("RMSE (Target Error)" + (" [log]" if stat_is_outlier else ""), fontsize=12, fontweight='bold')
        ax.set_title(f"Comparison of 3 Methods - Regressor: {rname}\n(Mean gain GA+Neutro vs Regressor: {avg_gain:.1f}%){scale_note}", fontsize=12, fontweight='bold', pad=12)
        ax.set_xticks(levels)
        ax.set_xticklabels([f"{lv}%" for lv in levels])
        ax.grid(True, linestyle='--', alpha=0.5, which='both')
        ax.legend(fontsize=10, loc='best', framealpha=0.9)
        
        plt.tight_layout()
        single_path = per_reg_dir / f"comparison_{rname}.png"
        plt.savefig(single_path, dpi=200)
        plt.close(fig)
        print(f"  [OK] Saved: {single_path.name}  (log_scale={stat_is_outlier})")
        
    # 6. Plot COMBINED GRID (all 14 regressors on a single figure)
    print("\nGenerating combined grid plot for all regressors...")
    n_regs = len(regressors)
    ncols = 4
    nrows = int(np.ceil(n_regs / ncols))
    
    fig, axes = plt.subplots(nrows, ncols, figsize=(20, 4.2 * nrows), sharex=False, sharey=False)
    axes = axes.flatten()
    
    for idx, rname in enumerate(regressors):
        ax = axes[idx]
        sub = df_merged[df_merged["regressor"] == rname].sort_values("missing_percent")
        
        x = sub["missing_percent"].values
        y_stat = sub["stat_baseline_rmse"].values
        y_reg = sub["baseline_rmse"].values
        y_neutro = sub["neutro_rmse"].values
        
        # Detect outlier stat baseline for grid view
        max_useful = max(np.nanmax(y_reg), np.nanmax(y_neutro))
        stat_is_outlier = np.nanmax(y_stat) > 10 * max_useful if max_useful > 0 else False
        
        if stat_is_outlier:
            y_stat_plot   = np.where(y_stat > 0, y_stat, 1e-9)
            y_reg_plot    = np.where(y_reg > 0, y_reg, 1e-9)
            y_neutro_plot = np.where(y_neutro > 0, y_neutro, 1e-9)
            ax.set_yscale("log")
            log_tag = " [log]"
        else:
            y_stat_plot   = y_stat
            y_reg_plot    = y_reg
            y_neutro_plot = y_neutro
            log_tag = ""
        
        ax.plot(x, y_stat_plot, marker='^', linestyle=':', color='#E74C3C', linewidth=1.5, markersize=5, label='Baseline (Statistical)')
        ax.plot(x, y_reg_plot, marker='s', linestyle='--', color='#2980B9', linewidth=1.5, markersize=5, label='Classical Regressor')
        ax.plot(x, y_neutro_plot, marker='o', linestyle='-', color='#27AE60', linewidth=2, markersize=6, label='GA + Neutrosophic')
        
        ax.fill_between(x, y_reg_plot, y_neutro_plot, where=(y_neutro_plot < y_reg_plot), color='#2ECC71', alpha=0.15)
        
        avg_gain = sub['gain_vs_reg_pct'].mean()
        ax.set_title(f"{rname}{log_tag}\n(Mean gain: {avg_gain:.1f}%)", fontsize=10, fontweight='bold')
        ax.set_xticks(levels)
        ax.set_xticklabels([f"{lv}%" for lv in levels], fontsize=8)
        ax.tick_params(axis='y', labelsize=8)
        ax.grid(True, linestyle='--', alpha=0.4, which='both')
        
        if idx == 0:
            ax.legend(fontsize=8, loc='best')
            
    # Hide unused subplots
    for j in range(idx + 1, len(axes)):
        axes[j].axis('off')
        
    plt.suptitle("Full Comparison by Regressor: Statistical Baseline vs Classical Regressor vs GA + Neutrosophic\n(* = log scale applied when the Statistical Baseline is out of range)", fontsize=14, fontweight='bold', y=0.998)
    plt.tight_layout()
    grid_path = out_dir / "per_regressor_grid_comparison.png"
    plt.savefig(grid_path, dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(f"\n[OK] Saved overall grid comparison to: {grid_path}")
    
    # 7. Print summary table to console
    print("\n" + "=" * 110)
    print(f"{'Regressor':<18} | {'Stat RMSE (mean)':<16} | {'Reg RMSE (mean)':<16} | {'Neutro RMSE (mean)':<18} | {'Gain vs Reg (%)':<15}")
    print("-" * 110)
    
    summary_by_reg = df_merged.groupby("regressor").agg({
        "stat_baseline_rmse": "mean",
        "baseline_rmse": "mean",
        "neutro_rmse": "mean",
        "gain_vs_reg_pct": "mean"
    }).reset_index()
    
    for _, row in summary_by_reg.iterrows():
        print(f"{row['regressor']:<18} | {row['stat_baseline_rmse']:<16.4f} | {row['baseline_rmse']:<16.4f} | {row['neutro_rmse']:<18.4f} | {row['gain_vs_reg_pct']:>13.2f}%")
    print("=" * 110)

if __name__ == "__main__":
    main()
