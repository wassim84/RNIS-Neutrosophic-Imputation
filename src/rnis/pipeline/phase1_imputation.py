#!/usr/bin/env python3
"""
Phase 1: Classic Missing-Data Treatment
- Reads configuration from JSON
- Injects missingness in the feature most correlated with target
- Evaluates statistical and regression imputers
- Computes RMSE, MAE, R²
- Saves results to CSV and MySQL
- Saves best imputed dataset


To run use python phase1_imputation.py --config config.json

"""

from rnis.paths import CONFIG_PATH, PHASE1_DIR
import json
import pandas as pd
import numpy as np
import os
from pathlib import Path
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor, GradientBoostingRegressor
from sklearn.svm import SVR
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from rnis.core.db_utils import DatabaseHandler
from rnis.core.grid_search_utils import get_best_regressor
import warnings
warnings.filterwarnings("ignore")

# Optional imports
try:
    from xgboost import XGBRegressor
except:
    XGBRegressor = None

try:
    import lightgbm as lgb
    LGBMRegressor = lgb.LGBMRegressor
except:
    LGBMRegressor = None

try:
    from catboost import CatBoostRegressor
except:
    CatBoostRegressor = None

# ---------------- Helper Functions ----------------

def rmse(y_true, y_pred):
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))

def inject_missing(X, feature, missing_percent, random_state=42):
    X_missing = X.copy()
    rng = np.random.RandomState(random_state)
    n = int(len(X) * missing_percent / 100)
    idx_missing = rng.choice(X.index, size=n, replace=False)
    X_missing.loc[idx_missing, feature] = np.nan
    return X_missing, idx_missing

def get_regressor(name):
    regressors = {
        "LinearRegression": LinearRegression(),
        "Ridge": Ridge(),
        "Lasso": Lasso(),
        "ElasticNet": ElasticNet(),
        "KNN": KNeighborsRegressor(),
        "DecisionTree": DecisionTreeRegressor(),
        "RandomForest": RandomForestRegressor(random_state=42),
        "ExtraTrees": ExtraTreesRegressor(random_state=42),
        "GradientBoosting": GradientBoostingRegressor(random_state=42),
        "SVR": SVR(),
        "MLP": MLPRegressor(max_iter=500, random_state=42)
    }
    if name == "XGBoost" and XGBRegressor is not None:
        return XGBRegressor(random_state=42)
    if name == "LightGBM" and LGBMRegressor is not None:
        return LGBMRegressor(random_state=42)
    if name == "CatBoost" and CatBoostRegressor is not None:
        return CatBoostRegressor(verbose=0, random_state=42)
    return regressors.get(name, None)

# ---------------- Main Script ----------------

def main(config_file):
    # Load JSON config
    with open(config_file) as f:
        config = json.load(f)

    dataset_path = config["dataset_path"]
    target_main = config["target_main"]
    fmax = config["feature_max_corr"]
    missing_start = config["missingness"]["start"]
    missing_end = config["missingness"]["end"]
    missing_step = config["missingness"]["step"]
    stat_imputers = config["statistical_imputers"]
    regressor_names = config["regressors"]
    mysql_conf = config["mysql"]
    gs_cfg = config.get("grid_search", {})
    gs_enabled = bool(gs_cfg.get("enabled", False))
    gs_cv = int(gs_cfg.get("cv", 5))

    # Load dataset
    df = pd.read_csv(dataset_path)
    if target_main not in df.columns:
        raise ValueError(f"Target '{target_main}' not in dataset")
    if fmax not in df.columns:
        raise ValueError(f"Feature max correlation '{fmax}' not in dataset")

    X_full = df.drop(columns=[target_main])
    y_full = df[target_main]

    results_list = []

    # Loop over missingness levels
    for missing_percent in range(missing_start, missing_end + 1, missing_step):
        print(f"\n--- Missingness: {missing_percent}% ---")
        X_missing, idx_missing = inject_missing(X_full, fmax, missing_percent)

        obs_idx = X_missing.index[X_missing[fmax].notnull()]
        # Split de validation interne aux lignes observées (aucune fuite des lignes de test idx_missing)
        obs_tr_idx, obs_val_idx = train_test_split(obs_idx, test_size=0.2, random_state=42)

        # --------- Statistical Imputation ---------
        for imputer_name in stat_imputers:
            strategy = imputer_name if imputer_name in ["mean", "median", "most_frequent"] else "mean"

            # 1. Évaluation sur validation interne
            imp_val = SimpleImputer(strategy=strategy)
            imp_val.fit(X_missing.loc[obs_tr_idx, [fmax]])
            y_val_pred = np.full(len(obs_val_idx), imp_val.statistics_[0])
            y_val_true = X_full.loc[obs_val_idx, fmax]
            val_score = rmse(y_val_true, y_val_pred)

            # 2. Entraînement sur toutes les lignes observées pour test
            imp_full = SimpleImputer(strategy=strategy)
            imp_full.fit(X_missing.loc[obs_idx, [fmax]])
            y_test_pred = imp_full.transform(X_missing.loc[idx_missing, [fmax]]).ravel()
            y_test_true = X_full.loc[idx_missing, fmax]

            results_list.append({
                "missing_percent": missing_percent,
                "imputer_type": "Statistical",
                "imputer_name": imputer_name,
                "val_rmse": val_score,
                "rmse": rmse(y_test_true, y_test_pred),
                "mae": mean_absolute_error(y_test_true, y_test_pred),
                "r2": r2_score(y_test_true, y_test_pred)
            })
            print(f"[Stat] {imputer_name}: Val-RMSE={val_score:.4f}, Test-RMSE={results_list[-1]['rmse']:.4f}, MAE={results_list[-1]['mae']:.4f}, R2={results_list[-1]['r2']:.4f}")

        # --------- Regression Imputation ---------
        for reg_name in regressor_names:
            X_tr = X_missing.loc[obs_tr_idx].drop(columns=[fmax])
            y_tr = X_missing.loc[obs_tr_idx, fmax]
            X_val = X_missing.loc[obs_val_idx].drop(columns=[fmax])
            y_val_true = X_full.loc[obs_val_idx, fmax]

            X_full_obs = X_missing.loc[obs_idx].drop(columns=[fmax])
            y_full_obs = X_missing.loc[obs_idx, fmax]
            X_test = X_missing.loc[idx_missing].drop(columns=[fmax])
            y_test_true = X_full.loc[idx_missing, fmax]

            try:
                # 1. Évaluation sur validation interne
                reg_val, best_params, _ = get_best_regressor(
                    reg_name, X_tr, y_tr, cv=gs_cv, seed=42, enabled=gs_enabled
                )
                if reg_val is None:
                    continue
                if not gs_enabled:
                    reg_val.fit(X_tr, y_tr)
                y_val_pred = reg_val.predict(X_val)
                val_score = rmse(y_val_true, y_val_pred)

                # 2. Entraînement sur toutes les lignes observées pour test
                reg_full, _, _ = get_best_regressor(
                    reg_name, X_full_obs, y_full_obs, cv=gs_cv, seed=42, enabled=gs_enabled
                )
                if not gs_enabled and reg_full is not None:
                    reg_full.fit(X_full_obs, y_full_obs)
                y_test_pred = reg_full.predict(X_test) if reg_full is not None else y_val_pred[:len(X_test)]

                res_entry = {
                    "missing_percent": missing_percent,
                    "imputer_type": "Regression",
                    "imputer_name": reg_name,
                    "val_rmse": val_score,
                    "rmse": rmse(y_test_true, y_test_pred),
                    "mae": mean_absolute_error(y_test_true, y_test_pred),
                    "r2": r2_score(y_test_true, y_test_pred),
                    "best_params": str(best_params) if best_params else ""
                }
                results_list.append(res_entry)
                print(f"[Reg] {reg_name}: Val-RMSE={val_score:.4f}, Test-RMSE={res_entry['rmse']:.4f}, MAE={res_entry['mae']:.4f}, R2={res_entry['r2']:.4f}")
            except Exception as e:
                print(f"Skipping {reg_name} due to error: {e}")

        # Sélection du meilleur imputeur SUR LA VALIDATION INTERNE (min val_rmse)
        current_level_results = [r for r in results_list if r["missing_percent"] == missing_percent]
        if current_level_results:
            best_curr = min(current_level_results, key=lambda x: x["val_rmse"])
            print(f"   -> Best for {missing_percent}% (sélectionné sur Val-RMSE={best_curr['val_rmse']:.4f}): {best_curr['imputer_name']}")
            
            # Reconstitution du dataset imputé avec le meilleur modèle retenu
            X_best_imputed = X_missing.copy()
            if best_curr["imputer_type"] == "Statistical":
                imp = SimpleImputer(strategy=best_curr["imputer_name"])
                X_best_imputed[[fmax]] = imp.fit_transform(X_best_imputed[[fmax]])
            elif best_curr["imputer_type"] == "Regression":
                train_idx = X_missing.index[X_missing[fmax].notnull()]
                X_train = X_missing.loc[train_idx].drop(columns=[fmax])
                y_train = X_missing.loc[train_idx, fmax]
                reg, _, _ = get_best_regressor(
                    best_curr["imputer_name"], X_train, y_train, cv=gs_cv, seed=42, enabled=gs_enabled
                )
                if not gs_enabled and reg is not None:
                    reg.fit(X_train, y_train)
                test_idx = X_missing.index[X_missing[fmax].isnull()]
                if len(test_idx) > 0 and reg is not None:
                    preds = reg.predict(X_missing.loc[test_idx].drop(columns=[fmax]))
                    X_best_imputed.loc[test_idx, fmax] = preds

            level_dir = PHASE1_DIR / f"missing_{missing_percent}"
            level_dir.mkdir(parents=True, exist_ok=True)
            X_best_imputed[target_main] = y_full
            best_csv_path = level_dir / f"best_imputed_{missing_percent}.csv"
            X_best_imputed.to_csv(best_csv_path, index=False)
            print(f"   -> Saved best imputed dataset to {best_csv_path}")


    # ---------------- Save results ----------------
    results_df = pd.DataFrame(results_list)
    out_dir = PHASE1_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    results_csv = out_dir / "imputation_results.csv"
    results_df.to_csv(results_csv, index=False)
    print(f"\nResults saved to {results_csv}")

    # Save best imputed dataset (choose lowest validation RMSE overall)
    best_row = results_df.loc[results_df["val_rmse"].idxmin()]
    print(f"\nBest imputer: {best_row['imputer_name']} ({best_row['imputer_type']}) at missing {best_row['missing_percent']}% (Val-RMSE={best_row['val_rmse']:.4f})")

    # Reconstruct dataset using the best imputer at highest missingness
    X_missing, _ = inject_missing(X_full, fmax, best_row['missing_percent'])
    if best_row['imputer_type'] == "Statistical":
        if best_row['imputer_name'] == "mean":
            imp = SimpleImputer(strategy="mean")
        elif best_row['imputer_name'] == "median":
            imp = SimpleImputer(strategy="median")
        else:
            imp = SimpleImputer(strategy="most_frequent")
        X_imputed = X_missing.copy()
        X_imputed[[fmax]] = imp.fit_transform(X_imputed[[fmax]])
    else:
        train_idx = X_missing.index[X_missing[fmax].notnull()]
        X_train = X_missing.loc[train_idx].drop(columns=[fmax])
        y_train = X_missing.loc[train_idx, fmax]
        X_imputed = X_missing.copy()
        reg, _, _ = get_best_regressor(
            best_row['imputer_name'], X_train, y_train, cv=gs_cv, seed=42, enabled=gs_enabled
        )
        if not gs_enabled and reg is not None:
            reg.fit(X_train, y_train)
        test_idx = X_missing.index[X_missing[fmax].isnull()]
        if reg is not None:
            X_imputed.loc[test_idx, fmax] = reg.predict(X_imputed.loc[test_idx].drop(columns=[fmax]))

    final_imputed_df = X_imputed.copy()
    final_imputed_df[target_main] = y_full
    final_csv = out_dir / "best_imputed_dataset.csv"
    final_imputed_df.to_csv(final_csv, index=False)
    print(f"Best imputed dataset saved to {final_csv}")

    # ---------------- Optional: Save results to MySQL ----------------
    # ---------------- Save results to MySQL ----------------
    try:
        db = DatabaseHandler(config_file)
        if db.connect():
            db.create_tables()
            print("Connected to MySQL. Saving results...")
            for _, row in results_df.iterrows():
                # Phase 1 measures Feature Reconstruction error, so target_model is "FeatureReconstruction"
                db.insert_imputation_result(
                    miss_pct=row["missing_percent"],
                    imp_type=row["imputer_type"],
                    imp_name=row["imputer_name"],
                    target_model="FeatureReconstruction", 
                    rmse=row["rmse"],
                    mae=row["mae"],
                    r2=row["r2"]
                )
            db.close()
            print("Results saved to MySQL database.")
    except Exception as e:
        print(f"MySQL saving skipped due to error: {e}")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Phase 1: Missing-data treatment")
    parser.add_argument("--config", type=str, default=str(CONFIG_PATH), help="Path to JSON config file")
    args = parser.parse_args()
    main(args.config)
