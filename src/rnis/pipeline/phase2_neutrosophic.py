#!/usr/bin/env python3
"""
Phase 2: Neutrosophic Imputation
- Reads best imputed dataset from Phase 1
- Applies neutrosophic imputation on selected feature
- Computes RMSE, MAE, R² against original values
- Saves results for comparison

python phase2_neutrosophic.py --config config.json \
                              --phase1 phase1_results/best_imputed_dataset.csv \
                              --original data/stats.csv

python phase2_neutrosophic.py --config config.json  --phase1 phase1_results/best_imputed_dataset.csv  --original data/Life_Style_Data_numeric.csv

"""

from rnis.paths import CONFIG_PATH, PHASE1_DIR, PHASE2_DIR
import json
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import warnings
warnings.filterwarnings("ignore")

# ---------------- Helper Functions ----------------

def rmse(y_true, y_pred):
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))

def neutrosophic_impute(x, T_factor=0.9, I_factor=0.05, F_factor=0.05, random_state=42):
    """
    Simple neutrosophic imputation:
    - T = trustworthy part
    - I = indeterminate part
    - F = false part
    - Imputed value = x*T + x*(1+noise)*I + mean(x)*F
    """
    rng = np.random.RandomState(random_state)
    x_imputed = x.copy()
    missing_idx = x.index[x.isnull()]
    mean_val = x.mean()
    for idx in missing_idx:
        true_part = 0 if pd.isna(x[idx]) else x[idx]*T_factor
        indet_part = mean_val * I_factor * (1 + rng.randn()*0.1)
        false_part = mean_val * F_factor
        x_imputed[idx] = true_part + indet_part + false_part
    return x_imputed

# ---------------- Main Script ----------------

def inject_missing(series, missing_percent, random_state=42):
    """Inject missing values into a series."""
    rng = np.random.RandomState(random_state)
    s_missing = series.copy()
    n = int(len(series) * missing_percent / 100)
    idx_missing = rng.choice(series.index, size=n, replace=False)
    s_missing.loc[idx_missing] = np.nan
    return s_missing, idx_missing

def main(config_file, phase1_csv, original_csv):
    # Load JSON config
    with open(config_file) as f:
        config = json.load(f)

    target_main = config["target_main"]
    fmax = config["feature_max_corr"]
    # Use same missingness level as Phase 1 for fair comparison
    missing_percent = config["missingness"]["end"]  # Use highest missingness level

    # Load datasets
    df_imputed = pd.read_csv(phase1_csv)
    df_original = pd.read_csv(original_csv)

    if target_main not in df_original.columns or fmax not in df_original.columns:
        raise ValueError(f"Columns {target_main} or {fmax} missing in original dataset")

    # Copy original fmax values (ground truth)
    fmax_original = df_original[fmax].copy()

    # Inject missingness into original data (same random state for reproducibility)
    fmax_with_missing, idx_missing = inject_missing(fmax_original, missing_percent, random_state=42)

    # ---------------- Neutrosophic Imputation ----------------
    fmax_neutro = neutrosophic_impute(fmax_with_missing)

    # ---------------- Evaluation ----------------
    # Evaluate only on the indices where we injected missing values
    y_true = fmax_original.loc[idx_missing]
    y_pred = fmax_neutro.loc[idx_missing]

    rmse_val = rmse(y_true, y_pred)
    mae_val = mean_absolute_error(y_true, y_pred)
    r2_val = r2_score(y_true, y_pred)

    results = pd.DataFrame([{
        "feature": fmax,
        "method": "Neutrosophic",
        "rmse": rmse_val,
        "mae": mae_val,
        "r2": r2_val
    }])

    # ---------------- Save Results ----------------
    out_dir = PHASE2_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    results_csv = out_dir / "neutrosophic_results.csv"
    results.to_csv(results_csv, index=False)
    print(f"Neutrosophic evaluation saved to {results_csv}")
    print(f"RMSE={rmse_val:.4f}, MAE={mae_val:.4f}, R2={r2_val:.4f}")

    # Save final neutrosophic-imputed dataset
    df_neutro = df_imputed.copy()
    df_neutro[fmax] = fmax_neutro
    neutro_csv = out_dir / "best_neutrosophic_dataset.csv"
    df_neutro.to_csv(neutro_csv, index=False)
    print(f"Neutrosophic imputed dataset saved to {neutro_csv}")

    # ---------------- Optional: Compare Phase 1 vs Phase 2 ----------------
    # Load Phase 1 results
    phase1_results = pd.read_csv(str(PHASE1_DIR / "imputation_results.csv"))
    best_phase1 = phase1_results.loc[phase1_results["rmse"].idxmin()]
    print(f"\nPhase 1 best imputer: {best_phase1['imputer_name']} (RMSE={best_phase1['rmse']:.4f})")
    print(f"Phase 2 neutrosophic RMSE: {rmse_val:.4f}")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Phase 2: Neutrosophic imputation")
    parser.add_argument("--config", type=str, default=str(CONFIG_PATH), help="Path to JSON config file")
    parser.add_argument("--phase1", type=str, required=True, help="Path to Phase 1 best imputed dataset CSV")
    parser.add_argument("--original", type=str, default=None, help="Path to original complete dataset CSV")
    args = parser.parse_args()
    if args.original is None:
        with open(args.config) as f:
            cfg = json.load(f)
        args.original = cfg["dataset_path"]
    main(args.config, args.phase1, args.original)
