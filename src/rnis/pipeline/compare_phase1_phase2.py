#!/usr/bin/env python3
r"""
Master script: Phase1 + Phase2 comparison across missingness levels (Option B)

What it does:
- Reads configuration from JSON (dataset, target, fmax, imputers, regressors, missingness range)
- For each missingness level:
    - Inject missing values into fmax
    - Run statistical imputers and regression imputers
    - Compute RMSE/MAE/R2 on the held-out (injected) missing entries
    - Select the best classical imputer (lowest RMSE) and save the imputed dataset for that level
    - Apply neutrosophic imputation to the same dataset and compute RMSE/MAE/R2
- Aggregate results in a single table
- Save results CSV and plots (RMSE, MAE, R2 vs missingness)

python .\compare_phase1_phase2.py --config .\config.json

"""

from rnis.paths import COMPARE_DIR, CONFIG_PATH
import json
import numpy as np
import pandas as pd
from pathlib import Path
import os
import warnings
warnings.filterwarnings("ignore")
from rnis.core.db_utils import DatabaseHandler

# sklearn imports
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor, GradientBoostingRegressor
from sklearn.svm import SVR
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from rnis.core.grid_search_utils import get_best_regressor

# Optional libraries
try:
    from xgboost import XGBRegressor
except Exception:
    XGBRegressor = None

try:
    import lightgbm as lgb
    LGBMRegressor = lgb.LGBMRegressor
except Exception:
    LGBMRegressor = None

try:
    from catboost import CatBoostRegressor
except Exception:
    CatBoostRegressor = None

# plotting
import matplotlib.pyplot as plt

# ---------- Helpers ----------
def rmse(y_true, y_pred):
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))

def inject_missing(X, feature, missing_percent, random_state=None):
    X_missing = X.copy()
    rng = np.random.RandomState(random_state)
    n = int(len(X) * missing_percent / 100)
    if n <= 0:
        return X_missing, np.array([], dtype=int)
    idx_missing = rng.choice(X.index, size=n, replace=False)
    X_missing.loc[idx_missing, feature] = np.nan
    return X_missing, idx_missing

def get_regressor(name, seed=42):
    base = {
        "LinearRegression": LinearRegression(),
        "Ridge": Ridge(random_state=seed),
        "Lasso": Lasso(random_state=seed),
        "ElasticNet": ElasticNet(random_state=seed),
        "KNN": KNeighborsRegressor(),
        "DecisionTree": DecisionTreeRegressor(random_state=seed),
        "RandomForest": RandomForestRegressor(random_state=seed, n_jobs=-1),
        "ExtraTrees": ExtraTreesRegressor(random_state=seed, n_jobs=-1),
        "GradientBoosting": GradientBoostingRegressor(random_state=seed),
        "SVR": SVR(),
        "MLP": MLPRegressor(max_iter=500, random_state=seed)
    }
    if name == "XGBoost" and XGBRegressor is not None:
        return XGBRegressor(random_state=seed, n_jobs=1, verbosity=0)
    if name == "LightGBM" and LGBMRegressor is not None:
        return LGBMRegressor(random_state=seed)
    if name == "CatBoost" and CatBoostRegressor is not None:
        return CatBoostRegressor(verbose=0, random_state=seed)
    return base.get(name, None)

def get_target_model(name, seed=42):
    models = {
        "LinearRegression": LinearRegression(),
        "Ridge": Ridge(random_state=seed),
        "Lasso": Lasso(random_state=seed),
        "ElasticNet": ElasticNet(random_state=seed),
        "KNN": KNeighborsRegressor(),
        "DecisionTree": DecisionTreeRegressor(random_state=seed),
        "RandomForest": RandomForestRegressor(random_state=seed, n_jobs=-1),
        "ExtraTrees": ExtraTreesRegressor(random_state=seed, n_jobs=-1),
        "GradientBoosting": GradientBoostingRegressor(random_state=seed),
        "SVR": SVR(),
        "MLP": MLPRegressor(max_iter=500, random_state=seed)
    }
    if name == "XGBoost" and XGBRegressor is not None:
        return XGBRegressor(random_state=seed, n_jobs=1, verbosity=0)
    if name == "LightGBM" and LGBMRegressor is not None:
        return LGBMRegressor(random_state=seed)
    if name == "CatBoost" and CatBoostRegressor is not None:
        return CatBoostRegressor(verbose=0, random_state=seed)
    return models.get(name, None)

def neutrosophic_impute_series(series, T=0.9, I=0.07, F=0.03, rng_seed=42):
    """
    Simple neutrosophic imputation on a pandas Series:
      - T: degree of truth weight
      - I: indeterminacy weight (small random perturbation around mean)
      - F: falsity weight (use global mean or median)
    The formulation below is intentionally simple and interpretable:
      imputed = T*pred + I*(mean*(1+noise)) + F*(median)
    For missing locations, pred is set to 0 because we don't know a predicted value.
    We use mean/median of observed values as anchors.
    """
    rng = np.random.RandomState(rng_seed)
    s = series.copy()
    obs_mask = s.notnull()
    mean_val = float(s[obs_mask].mean()) if obs_mask.any() else 0.0
    median_val = float(s[obs_mask].median()) if obs_mask.any() else 0.0

    missing_idx = s.index[s.isnull()]
    # If we have some non-missing values, create a baseline prediction using mean (or median).
    # This neutrosophic imputer intentionally does not use external regressors.
    for idx in missing_idx:
        noise = rng.randn() * 0.05  # small noise
        indet = mean_val * (1.0 + noise)
        imputed_val = T * 0.0 + I * indet + F * median_val  # T*0 because we don't have a model-based pred here
        # ensure fallback to mean if result is NaN
        if pd.isna(imputed_val):
            imputed_val = mean_val
        s.at[idx] = imputed_val
    return s

def neutrosophic_convex_anchor_impute_fmax(X_missing, fmax_col, seed, candidates, T=0.9, I=0.07, F=0.03, gs_enabled=False, gs_cv=5):
    """
    Opérateur NeutroConvexAnchor : T*pred + I*(pred + bruit) + F*anchor_median.
    Cet opérateur est une variante d'ancrage convexe distincte de la méthode principale neutro_bounds.
    """
    rng = np.random.RandomState(seed)
    s = X_missing[fmax_col].copy()
    obs_mask = s.notnull()
    anchor_median = float(s[obs_mask].median()) if obs_mask.any() else 0.0

    train_idx = X_missing.index[obs_mask]
    X_train = X_missing.loc[train_idx].drop(columns=[fmax_col])
    y_train = s.loc[train_idx].astype(float)

    if len(X_train) == 0 or X_train.shape[1] == 0:
        out = s.copy()
        missing_idx = s.index[s.isnull()]
        for idx in missing_idx:
            noise = rng.randn() * 0.05
            indet = anchor_median * (1.0 + noise)
            out.at[idx] = I * indet + F * anchor_median
        return out

    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train, y_train, test_size=0.2, random_state=seed
    )

    best_reg = None
    best_rmse = float("inf")
    for name in candidates:
        try:
            reg, _, _ = get_best_regressor(name, X_tr, y_tr, cv=gs_cv, seed=seed, enabled=gs_enabled)
            if reg is None:
                continue
            if not gs_enabled:
                reg.fit(X_tr, y_tr)
            preds = reg.predict(X_val)
            score = rmse(y_val, preds)
            if score < best_rmse:
                best_rmse = score
                best_reg = reg
        except Exception:
            continue

    if best_reg is None:
        out = s.copy()
        missing_idx = s.index[s.isnull()]
        for idx in missing_idx:
            noise = rng.randn() * 0.05
            indet = anchor_median * (1.0 + noise)
            out.at[idx] = I * indet + F * anchor_median
        return out

    # Refit best selected model on full observed training data
    best_reg.fit(X_train, y_train)

    train_preds = best_reg.predict(X_train)
    resid = y_train.values - train_preds
    resid_std = float(np.std(resid)) if len(resid) > 1 else 0.0
    if not np.isfinite(resid_std):
        resid_std = 0.0

    missing_idx = s.index[s.isnull()]
    if len(missing_idx) == 0:
        return s

    X_test = X_missing.loc[missing_idx].drop(columns=[fmax_col])
    preds = best_reg.predict(X_test)

    out = s.copy()
    for i, idx in enumerate(missing_idx):
        pred = float(preds[i])
        noise = rng.randn() * resid_std
        indet = pred + noise
        imputed_val = T * pred + I * indet + F * anchor_median
        if pd.isna(imputed_val):
            imputed_val = anchor_median
        out.at[idx] = imputed_val
    return out

# Alias pour retro-compatibilite
neutrosophic_model_based_impute_fmax = neutrosophic_convex_anchor_impute_fmax

def evaluate_imputation(true_values, imputed_values):
    # Both are pandas Series aligned on index
    mask = true_values.index.intersection(imputed_values.index)
    y_true = true_values.loc[mask].astype(float)
    y_pred = imputed_values.loc[mask].astype(float)
    return {
        "rmse": rmse(y_true, y_pred),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred))
    }

def evaluate_target_prediction(X, y, model_name, seed=42, test_size=0.2, gs_enabled=False, gs_cv=5):
    X_proc = pd.get_dummies(X, drop_first=False)
    X_train, X_test, y_train, y_test = train_test_split(
        X_proc, y, test_size=test_size, random_state=seed
    )
    model, best_params, _ = get_best_regressor(model_name, X_train, y_train, cv=gs_cv, seed=seed, enabled=gs_enabled)
    if model is None:
        raise ValueError(f"Unknown/unavailable target model '{model_name}'")
    if not gs_enabled:
        model.fit(X_train, y_train)
    preds = model.predict(X_test)
    return {
        "rmse": rmse(y_test, preds),
        "mae": float(mean_absolute_error(y_test, preds)),
        "r2": float(r2_score(y_test, preds)),
        "best_params": best_params
    }

def aggregate_metrics(metrics_list):
    # mean aggregation; lower RMSE/MAE is better, higher R2 is better
    if not metrics_list:
        return {"rmse": float("inf"), "mae": float("inf"), "r2": float("-inf")}
    return {
        "rmse": float(np.mean([m["rmse"] for m in metrics_list])),
        "mae": float(np.mean([m["mae"] for m in metrics_list])),
        "r2": float(np.mean([m["r2"] for m in metrics_list]))
    }

# ---------- Master process ----------
def main(config_path):
    with open(config_path) as f:
        cfg = json.load(f)

    dataset_path = cfg["dataset_path"]
    target_main = cfg["target_main"]
    fmax = cfg["feature_max_corr"]
    missing_cfg = cfg["missingness"]
    stat_imputers = cfg["statistical_imputers"]
    reg_names = cfg["regressors"]
    target_models = cfg.get("target_models", ["RandomForest", "GradientBoosting", "LinearRegression"])
    gs_cfg = cfg.get("grid_search", {})
    gs_enabled = False  # Forced to False to prevent infinite runtime in this script
    gs_cv = int(gs_cfg.get("cv", 5))
    # Filter out unavailable target models
    available_targets = []
    for tm in target_models:
        if get_target_model(tm) is not None:
            available_targets.append(tm)
        else:
            print(f"Warning: Target model '{tm}' is not available/installed. Skipping.")
    target_models = available_targets

    out_root = Path(cfg.get("outdir", str(COMPARE_DIR)))
    out_root.mkdir(parents=True, exist_ok=True)

    seed = int(cfg.get("seed", 42))

    # Load dataset
    df = pd.read_csv(dataset_path)
    if target_main not in df.columns:
        raise ValueError(f"target_main '{target_main}' not found in dataset")
    if fmax not in df.columns:
        raise ValueError(f"feature_max_corr '{fmax}' not found in dataset")

    X_full = df.drop(columns=[target_main])
    y_full = df[target_main]

    summary_rows = []
    all_method_rows = []

    start = int(missing_cfg["start"])
    end = int(missing_cfg["end"])
    step = int(missing_cfg["step"])
    missing_levels = list(range(start, end + 1, step))

    for missing_percent in missing_levels:
        print(f"\n=== Missingness: {missing_percent}% ===")
        # Create missing version
        X_missing, missing_idx = inject_missing(X_full, fmax, missing_percent, random_state=seed)
        if len(missing_idx) == 0:
            print("No missing indices created for this level (n=0). Skipping.")
            continue

        classical_results = []

        # --- Statistical imputers ---
        for imp_name in stat_imputers:
            try:
                if imp_name == "mean":
                    imp = SimpleImputer(strategy="mean")
                elif imp_name == "median":
                    imp = SimpleImputer(strategy="median")
                elif imp_name == "most_frequent":
                    imp = SimpleImputer(strategy="most_frequent")
                else:
                    print(f"Unknown stat imputer '{imp_name}', skipping.")
                    continue
                X_stat = X_missing.copy()
                # fit on the column(s). we only need fmax column
                X_stat[[fmax]] = imp.fit_transform(X_stat[[fmax]])
                per_model = []
                for tm in target_models:
                    m = evaluate_target_prediction(X_stat, y_full, model_name=tm, seed=seed, gs_enabled=gs_enabled, gs_cv=gs_cv)
                    per_model.append(m)
                    all_method_rows.append({
                        "missing_percent": missing_percent,
                        "imputer_type": "Statistical",
                        "imputer_name": imp_name,
                        "target_model": tm,
                        "rmse": m["rmse"],
                        "mae": m["mae"],
                        "r2": m["r2"]
                    })
                metrics = aggregate_metrics(per_model)
                classical_results.append({
                    "type": "Statistical",
                    "name": imp_name,
                    "metrics": metrics,
                    "imputed_df": X_stat
                })
                print(f"[Stat] {imp_name}: AVG_TARGET_RMSE={metrics['rmse']:.4f}, AVG_TARGET_MAE={metrics['mae']:.4f}, AVG_TARGET_R2={metrics['r2']:.4f}")
            except Exception as e:
                print(f"Stat imputer {imp_name} failed: {e}")

        # --- Regression imputers ---
        for rname in reg_names:
            try:
                # Train regressor to predict fmax using remaining columns
                # Use rows where fmax is observed
                train_idx = X_missing.index[X_missing[fmax].notnull()]
                X_train = X_missing.loc[train_idx].drop(columns=[fmax])
                y_train = X_missing.loc[train_idx, fmax]
                test_idx = missing_idx
                X_test = X_missing.loc[test_idx].drop(columns=[fmax])
                # Fit and predict
                if len(X_train) == 0 or X_train.shape[1] == 0:
                    # no features to train on -> skip
                    print(f"Skipping {rname}: no training data or no features.")
                    continue
                reg, best_params, _ = get_best_regressor(rname, X_train, y_train, cv=gs_cv, seed=seed, enabled=gs_enabled)
                if reg is None:
                    print(f"Regressor '{rname}' not available/skipped.")
                    continue
                if not gs_enabled:
                    reg.fit(X_train, y_train)
                preds = reg.predict(X_test)
                X_reg_imputed = X_missing.copy()
                X_reg_imputed.loc[test_idx, fmax] = preds
                per_model = []
                for tm in target_models:
                    m = evaluate_target_prediction(X_reg_imputed, y_full, model_name=tm, seed=seed, gs_enabled=gs_enabled, gs_cv=gs_cv)
                    per_model.append(m)
                    all_method_rows.append({
                        "missing_percent": missing_percent,
                        "imputer_type": "Regression",
                        "imputer_name": rname,
                        "target_model": tm,
                        "rmse": m["rmse"],
                        "mae": m["mae"],
                        "r2": m["r2"]
                    })
                metrics = aggregate_metrics(per_model)
                classical_results.append({
                    "type": "Regression",
                    "name": rname,
                    "metrics": metrics,
                    "imputed_df": X_reg_imputed
                })
                print(f"[Reg] {rname}: AVG_TARGET_RMSE={metrics['rmse']:.4f}, AVG_TARGET_MAE={metrics['mae']:.4f}, AVG_TARGET_R2={metrics['r2']:.4f}")
            except Exception as e:
                print(f"Regressor {rname} failed: {e}")

        # Select best classical method by TARGET RMSE (tie-breaker by TARGET MAE then TARGET R2)
        if len(classical_results) == 0:
            print("No classical imputers succeeded for this missingness level.")
            continue

        # Create DataFrame to pick best
        rows_for_pick = []
        for item in classical_results:
            rows_for_pick.append({
                "type": item["type"],
                "name": item["name"],
                "rmse": item["metrics"]["rmse"],
                "mae": item["metrics"]["mae"],
                "r2": item["metrics"]["r2"]
            })
        pick_df = pd.DataFrame(rows_for_pick)
        pick_df = pick_df.sort_values(by=["rmse", "mae", "r2"], ascending=[True, True, False]).reset_index(drop=True)
        best_row = pick_df.iloc[0]
        # find corresponding imputed_df
        best_item = next(item for item in classical_results if item["name"] == best_row["name"] and item["type"] == best_row["type"])
        best_imputed_df = best_item["imputed_df"].copy()

        # Save best imputed dataset for this missingness level
        level_dir = out_root / f"missing_{missing_percent}"
        level_dir.mkdir(parents=True, exist_ok=True)
        best_imputed_csv = level_dir / f"best_imputed_{missing_percent}.csv"
        # Re-attach target for convenience
        out_df = best_imputed_df.copy()
        out_df[target_main] = y_full
        out_df.to_csv(best_imputed_csv, index=False)

        Tn = cfg.get("neutrosophic", {}).get("T", 0.9)
        In = cfg.get("neutrosophic", {}).get("I", 0.07)
        Fn = cfg.get("neutrosophic", {}).get("F", 0.03)
        candidates = cfg.get("neutrosophic", {}).get("model_candidates", reg_names)
        fmax_neutro_mb = neutrosophic_model_based_impute_fmax(
            X_missing,
            fmax_col=fmax,
            seed=seed,
            candidates=candidates,
            T=Tn,
            I=In,
            F=Fn,
            gs_enabled=gs_enabled,
            gs_cv=gs_cv
        )

        neutro_df = X_missing.copy()
        neutro_df[fmax] = fmax_neutro_mb
        neutro_df[target_main] = y_full
        neutro_csv = level_dir / f"neutrosophic_model_based_imputed_{missing_percent}.csv"
        neutro_df.to_csv(neutro_csv, index=False)

        neutro_per_model = []
        for tm in target_models:
            m = evaluate_target_prediction(neutro_df.drop(columns=[target_main]), y_full, model_name=tm, seed=seed, gs_enabled=gs_enabled, gs_cv=gs_cv)
            neutro_per_model.append(m)
            all_method_rows.append({
                "missing_percent": missing_percent,
                "imputer_type": "NeutrosophicModelBased",
                "imputer_name": "NeutrosophicModelBased",
                "target_model": tm,
                "rmse": m["rmse"],
                "mae": m["mae"],
                "r2": m["r2"]
            })
        neutro_metrics = aggregate_metrics(neutro_per_model)

        # Save classical best metrics
        classical_metrics = {
            "rmse": float(best_row["rmse"]),
            "mae": float(best_row["mae"]),
            "r2": float(best_row["r2"])
        }

        # Decide winner
        # Lower RMSE wins; if difference < 1e-8 consider tie
        eps = 1e-8
        if classical_metrics["rmse"] + eps < neutro_metrics["rmse"]:
            winner = "Classical"
        elif neutro_metrics["rmse"] + eps < classical_metrics["rmse"]:
            winner = "Neutrosophic"
        else:
            winner = "Tie"

        summary_rows.append({
            "missing_percent": missing_percent,
            "best_type": best_row["type"],
            "best_name": best_row["name"],
            "classical_rmse": classical_metrics["rmse"],
            "classical_mae": classical_metrics["mae"],
            "classical_r2": classical_metrics["r2"],
            "neutro_rmse": neutro_metrics["rmse"],
            "neutro_mae": neutro_metrics["mae"],
            "neutro_r2": neutro_metrics["r2"],
            "winner": winner,
            "classical_file": str(best_imputed_csv),
            "neutro_file": str(neutro_csv)
        })

    # Build summary DataFrame and save
    summary_df = pd.DataFrame(summary_rows).sort_values("missing_percent").reset_index(drop=True)
    summary_csv = out_root / "comparison_summary.csv"
    summary_df.to_csv(summary_csv, index=False)
    print(f"\nSummary saved to {summary_csv}")

    # Save detailed per-model metrics for all methods
    if len(all_method_rows) > 0:
        all_methods_df = pd.DataFrame(all_method_rows)
        all_methods_csv = out_root / "all_methods_target_metrics.csv"
        all_methods_df.to_csv(all_methods_csv, index=False)
        print(f"All-method target metrics saved to {all_methods_csv}")

        # --- Insert into MySQL ---
        try:
            db = DatabaseHandler(config_path)
            if db.connect():
                db.create_tables()
                print("Connected to MySQL. Saving all methods metrics...")
                for row in all_method_rows:
                    db.insert_imputation_result(
                        miss_pct=row["missing_percent"],
                        imp_type=row["imputer_type"],
                        imp_name=row["imputer_name"],
                        target_model=row["target_model"],
                        rmse=row["rmse"],
                        mae=row["mae"],
                        r2=row["r2"]
                    )
                db.close()
                print("All results saved to MySQL.")
        except Exception as e:
            print(f"MySQL saving failed: {e}")

    # ---------- Plots ----------
    # Plot RMSE comparison
    if len(summary_df) > 0:
        x = summary_df["missing_percent"].values
        plt.figure()
        plt.plot(x, summary_df["classical_rmse"].values, marker="o", label="Classical (best)")
        plt.plot(x, summary_df["neutro_rmse"].values, marker="o", label="Neutrosophic")
        plt.xlabel("Missingness (%)")
        plt.ylabel("RMSE")
        plt.title("RMSE: Classical vs Neutrosophic")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(out_root / "rmse_comparison.png")
        plt.close()

        # MAE
        plt.figure()
        plt.plot(x, summary_df["classical_mae"].values, marker="o", label="Classical (best)")
        plt.plot(x, summary_df["neutro_mae"].values, marker="o", label="Neutrosophic")
        plt.xlabel("Missingness (%)")
        plt.ylabel("MAE")
        plt.title("MAE: Classical vs Neutrosophic")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(out_root / "mae_comparison.png")
        plt.close()

        # R2
        plt.figure()
        plt.plot(x, summary_df["classical_r2"].values, marker="o", label="Classical (best)")
        plt.plot(x, summary_df["neutro_r2"].values, marker="o", label="Neutrosophic")
        plt.xlabel("Missingness (%)")
        plt.ylabel("R2")
        plt.title("R2: Classical vs Neutrosophic")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(out_root / "r2_comparison.png")
        plt.close()
        print(f"Plots saved to {out_root}")

    print("Done.")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Master compare Phase1 vs Phase2 (neutrosophic) across missingness levels")
    parser.add_argument("--config", default=str(CONFIG_PATH), help="Path to JSON config file")
    args = parser.parse_args()
    main(args.config)
