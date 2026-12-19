"""
regressors.py — les six régresseurs de la révision et leurs grilles (directive D13).
Réglage par GridSearchCV(cv=5, scoring='neg_root_mean_squared_error') sur les lignes fit uniquement.
"""
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.linear_model import Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from sklearn.neural_network import MLPRegressor

REGRESSORS = ["Ridge", "KNN", "RandomForest", "LightGBM", "SVR", "MLP"]

GRIDS = {
    "Ridge": {"alpha": [0.01, 0.1, 1, 10, 100]},
    "KNN": {"n_neighbors": [5, 10, 20, 50], "weights": ["uniform", "distance"]},
    "RandomForest": {"max_depth": [None, 10, 20], "min_samples_leaf": [1, 5, 10]},
    "LightGBM": {"num_leaves": [15, 31, 63], "learning_rate": [0.03, 0.1]},
    "SVR": {"C": [0.1, 1, 10], "epsilon": [0.01, 0.1]},
    "MLP": {"hidden_layer_sizes": [(64,), (128, 64)], "alpha": [1e-4, 1e-2]},
}


def make_regressor(name, seed):
    if name == "Ridge":
        return Ridge(random_state=seed)
    if name == "KNN":
        return KNeighborsRegressor()
    if name == "RandomForest":
        return RandomForestRegressor(n_estimators=100, n_jobs=1, random_state=seed)
    if name == "LightGBM":
        from lightgbm import LGBMRegressor
        return LGBMRegressor(n_estimators=500, random_state=seed, n_jobs=1, verbose=-1)
    if name == "SVR":
        return SVR()
    if name == "MLP":
        return MLPRegressor(max_iter=500, early_stopping=True, random_state=seed)
    raise ValueError(f"Régresseur inconnu : {name}")


def tuned_regressor(name, X_fit, y_fit, seed, cv=5, n_jobs=1):
    """Renvoie (modèle réajusté sur fit, meilleurs paramètres)."""
    gs = GridSearchCV(make_regressor(name, seed), GRIDS[name], cv=KFold(cv, shuffle=True, random_state=seed),
                      scoring="neg_root_mean_squared_error", n_jobs=n_jobs, refit=True)
    gs.fit(X_fit, y_fit)
    return gs.best_estimator_, gs.best_params_
