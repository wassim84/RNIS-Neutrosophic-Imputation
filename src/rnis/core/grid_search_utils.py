#!/usr/bin/env python3
"""
grid_search_utils.py
--------------------
Shared utility for GridSearchCV-based hyperparameter tuning.

Provides:
  - PARAM_GRIDS  : dict mapping regressor name → hyperparameter grid
  - get_best_regressor(name, X, y, cv=5, seed=42, enabled=True)
      Runs GridSearchCV and returns (best_estimator, best_params, cv_score).
      When enabled=False it just returns the default estimator (no tuning).

Usage
-----
from rnis.core.grid_search_utils import get_best_regressor

best_reg, best_params, cv_score = get_best_regressor(
    "RandomForest", X_train, y_train, cv=5, seed=42, enabled=True
)
best_reg.fit(X_train, y_train)   # already fitted inside; or re-fit on full data
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor, GradientBoostingRegressor
from sklearn.svm import SVR
from sklearn.neural_network import MLPRegressor

# Optional imports
try:
    from xgboost import XGBRegressor
    _HAS_XGB = True
except ImportError:
    XGBRegressor = None
    _HAS_XGB = False

try:
    import lightgbm as lgb
    LGBMRegressor = lgb.LGBMRegressor
    _HAS_LGB = True
except ImportError:
    LGBMRegressor = None
    _HAS_LGB = False

try:
    from catboost import CatBoostRegressor
    _HAS_CAT = True
except ImportError:
    CatBoostRegressor = None
    _HAS_CAT = False


# ---------------------------------------------------------------------------
# Parameter grids (kept tractable: avoid very large search spaces)
# ---------------------------------------------------------------------------
PARAM_GRIDS = {
    "LinearRegression": {
        "fit_intercept": [True, False]
    },
    "Ridge": {
        "alpha": [0.01, 0.1, 1.0, 10.0, 100.0]
    },
    "Lasso": {
        "alpha": [0.001, 0.01, 0.1, 1.0, 10.0]
    },
    "ElasticNet": {
        "alpha": [0.01, 0.1, 1.0],
        "l1_ratio": [0.2, 0.5, 0.8]
    },
    "KNN": {
        "n_neighbors": [3, 5, 7, 10],
        "weights": ["uniform", "distance"]
    },
    "DecisionTree": {
        "max_depth": [None, 3, 5, 10],
        "min_samples_split": [2, 5, 10]
    },
    "RandomForest": {
        "n_estimators": [50, 100],
        "max_depth": [None, 5, 10]
    },
    "ExtraTrees": {
        "n_estimators": [50, 100],
        "max_depth": [None, 5, 10]
    },
    "GradientBoosting": {
        "n_estimators": [50, 100],
        "learning_rate": [0.05, 0.1, 0.2],
        "max_depth": [3, 5]
    },
    "XGBoost": {
        "n_estimators": [50, 100],
        "learning_rate": [0.05, 0.1],
        "max_depth": [3, 5, 7]
    },
    "LightGBM": {
        "n_estimators": [50, 100],
        "learning_rate": [0.05, 0.1],
        "num_leaves": [31, 63]
    },
    "CatBoost": {
        "iterations": [50, 100],
        "learning_rate": [0.05, 0.1]
    },
    "SVR": {
        "svr__C": [0.1, 1.0, 10.0],
        "svr__kernel": ["rbf", "linear"],
        "svr__gamma": ["scale", "auto"]
    },
    "MLP": {
        "mlp__hidden_layer_sizes": [(50,), (100,), (100, 50)],
        "mlp__alpha": [0.0001, 0.001]
    },
}

import os
import tempfile

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# ---------------------------------------------------------------------------
# Default base estimators (unfitted)
# ---------------------------------------------------------------------------
def _base_estimator(name, seed=42):
    """Return a fresh unfitted default estimator for the given name.
    SVR and MLP are wrapped in a StandardScaler Pipeline to avoid divergence
    on un-normalized data. CatBoost uses a unique train_dir to avoid file locks.
    """
    if name == "SVR":
        return Pipeline([("scaler", StandardScaler()), ("svr", SVR())])
    if name == "MLP":
        return Pipeline([("scaler", StandardScaler()),
                         ("mlp", MLPRegressor(max_iter=1000, random_state=seed))])

    mapping = {
        "LinearRegression": LinearRegression(),
        "Ridge": Ridge(),
        "Lasso": Lasso(),
        "ElasticNet": ElasticNet(),
        "KNN": KNeighborsRegressor(),
        "DecisionTree": DecisionTreeRegressor(random_state=seed),
        "RandomForest": RandomForestRegressor(n_jobs=-1, random_state=seed),
        "ExtraTrees": ExtraTreesRegressor(n_jobs=-1, random_state=seed),
        "GradientBoosting": GradientBoostingRegressor(random_state=seed),
    }
    if name == "XGBoost" and _HAS_XGB:
        return XGBRegressor(n_jobs=-1, random_state=seed, verbosity=0)
    if name == "LightGBM" and _HAS_LGB:
        return LGBMRegressor(n_jobs=1, random_state=seed, verbose=-1)  # n_jobs=1: runs are already parallelised (joblib); -1 oversubscribes the CPU
    if name == "CatBoost" and _HAS_CAT:
        # Use a unique temporary directory to avoid file-lock conflicts
        train_dir = tempfile.mkdtemp(prefix="catboost_")
        return CatBoostRegressor(verbose=0, random_state=seed, train_dir=train_dir)
    return mapping.get(name, None)


# ---------------------------------------------------------------------------
# Main public API
# ---------------------------------------------------------------------------
def get_best_regressor(name, X, y, cv=5, seed=42, enabled=True, n_jobs=-1):
    """
    Run GridSearchCV for the given regressor name on (X, y).

    Parameters
    ----------
    name     : str   — regressor name (key in PARAM_GRIDS)
    X        : array-like or DataFrame
    y        : array-like or Series
    cv       : int   — number of folds (default 5)
    seed     : int   — random state
    enabled  : bool  — if False, skip grid search and return default estimator
    n_jobs   : int   — parallel jobs for GridSearchCV (-1 = all cores)

    Returns
    -------
    best_estimator : fitted sklearn estimator (fitted on full X, y after search)
    best_params    : dict  — best hyperparameters found (or {} if disabled)
    best_cv_score  : float — mean CV score (neg_root_mean_squared_error, so negative;
                             use abs() for RMSE). NaN if disabled.
    """
    estimator = _base_estimator(name, seed=seed)
    if estimator is None:
        return None, {}, float("nan")

    if not enabled or name not in PARAM_GRIDS:
        # No grid search — just return default estimator (unfitted)
        if not enabled:
            print(f"  [GridSearch OFF] {name}: using default hyperparameters")
        else:
            print(f"  [GridSearch] No param grid for '{name}', using defaults")
        return estimator, {}, float("nan")

    param_grid = PARAM_GRIDS[name]
    kf = KFold(n_splits=cv, shuffle=True, random_state=seed)

    gs = GridSearchCV(
        estimator,
        param_grid,
        cv=kf,
        scoring="neg_root_mean_squared_error",
        refit=True,          # re-fits best estimator on full (X, y) passed to gs.fit()
        n_jobs=n_jobs,
        error_score="raise"
    )

    try:
        gs.fit(X, y)
        best_params = gs.best_params_
        best_cv_score = float(gs.best_score_)   # negative RMSE
        best_estimator = gs.best_estimator_     # already fitted on full X, y
        print(f"  [GridSearch] {name}: best_params={best_params} | CV RMSE={abs(best_cv_score):.4f}")
        return best_estimator, best_params, best_cv_score
    except Exception as e:
        print(f"  [GridSearch] {name}: GridSearchCV failed ({e}). Falling back to defaults.")
        estimator = _base_estimator(name, seed=seed)
        return estimator, {}, float("nan")
