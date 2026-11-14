"""
tests/test_neutro_rowwise.py
============================
Tests du protocole de correction neutrosophique ligne par ligne (toute la colonne f_max) :
1. Longueur chromosome = 3*K + n.
2. inject_corruption : proportions, NaN sur les manquantes, erreur si les taux depassent 100 %.
3. Le cout local d'un bloc differe du cout complet d'une constante (meme minimiseur).
4. Permuter y ne change pas theta (la cible n'entre pas dans la correction).
5. Changer la vraie valeur des cellules manquantes ne change pas theta (pas de fuite de verite).
6. Reproductibilite deterministe avec seed = 42.
7. Sans corruption, les cellules saines sont peu modifiees.
8. Les erreurs grossieres sont detectees et corrigees.
"""

import copy
import numpy as np
import pandas as pd
import pytest

from rnis.core.neutro_rowwise import (
    CLEAN, MISSING, NOISY, GROSS,
    inject_corruption,
    decode_rowwise,
    knn_edges,
    rowwise_cfg,
    RowwiseObjective,
    run_level_rowwise,
)


@pytest.fixture
def synthetic_dataset():
    """f_max lineaire en X avec un bruit heteroscedastique (ecart-type croissant avec |X2|)."""
    rng = np.random.default_rng(42)
    n = 1000
    X0 = rng.normal(5, 1, n)
    X1 = rng.normal(3, 1, n)
    X2 = rng.normal(0, 1, n)
    f_max = 2.0 * X0 + 1.5 * X1 + rng.normal(0, 0.3 * (1.0 + np.abs(X2)), n)
    y = 10.0 * f_max + rng.normal(0, 1, n)
    df = pd.DataFrame({"X0": X0, "X1": X1, "X2": X2, "f_max": f_max, "y": y})
    cfg = {
        "target_main": "y",
        "feature_max_corr": "f_max",
        "rowwise": {
            "noise_rate": 10, "gross_rate": 5, "n_groups": 3,
            "ga": {"population_size": 16, "generations": 5, "cycles": 1, "block_size": 200},
        },
    }
    return df, cfg


def test_1_chromosome_length_3k_plus_n(synthetic_dataset):
    df, cfg = synthetic_dataset
    res = run_level_rowwise(df, cfg, rate=20, regressor_name="Ridge", seed=42)
    assert res["n_genes"] == 3 * res["K"] + len(df)
    assert len(res["theta"]) == 3 * res["K"] + len(df)


def test_2_inject_corruption():
    x = np.linspace(1.0, 10.0, 20000)
    x_obs, status = inject_corruption(x, np.random.default_rng(0), 20, 10, 0.15, 5, 4.0)
    shares = np.bincount(status, minlength=4) / len(x)
    assert np.allclose(shares, [0.65, 0.20, 0.10, 0.05], atol=0.01)
    assert np.all(np.isnan(x_obs[status == MISSING]))
    assert np.array_equal(x_obs[status == CLEAN], x[status == CLEAN])
    assert np.all(x_obs[status == NOISY] != x[status == NOISY])
    assert np.all(np.abs(x_obs[status == GROSS] - x[status == GROSS]) > 1.0)
    with pytest.raises(ValueError):
        inject_corruption(x, np.random.default_rng(0), 60, 30, 0.15, 20, 4.0)


def test_3_block_cost_matches_full_cost():
    rng = np.random.default_rng(1)
    n, K = 300, 3
    X = rng.normal(size=(n, 2))
    x_hat = rng.normal(5, 1, n)
    x_obs = x_hat + rng.normal(0, 0.5, n)
    x_obs[rng.random(n) < 0.2] = np.nan
    sigma = rng.uniform(0.2, 1.0, n)
    weights = rng.random(n)
    groups = rng.integers(0, K, n)
    ei, ej = knn_edges(X, k=5)
    obj = RowwiseObjective(x_obs, x_hat, sigma, weights, groups, K, ei, ej, rowwise_cfg({}))

    theta = rng.random(3 * K + n)
    tif, u = decode_rowwise(theta, K)
    c = obj.center(tif)
    rows = np.sort(rng.choice(n, 40, replace=False))
    u_pop = 2.0 * rng.random((5, len(rows))) - 1.0

    full = np.repeat(theta[None], 5, axis=0)
    full[:, 3 * K + rows] = (u_pop + 1.0) / 2.0
    diff_full = obj.full(full) - obj.full(theta[None])[0]
    diff_block = obj.block(rows, u_pop, u, c) - obj.block(rows, u[rows][None], u, c)[0]
    assert np.allclose(diff_full, diff_block)


def test_4_permuting_y_does_not_affect_correction(synthetic_dataset):
    df, cfg = synthetic_dataset
    res1 = run_level_rowwise(df, cfg, rate=20, regressor_name="Ridge", seed=42)
    df_perm = df.copy()
    df_perm["y"] = np.random.default_rng(999).permutation(df_perm["y"].values)
    res2 = run_level_rowwise(df_perm, cfg, rate=20, regressor_name="Ridge", seed=42)
    assert np.array_equal(res1["theta"], res2["theta"])


def test_5_truth_of_missing_cells_not_used(synthetic_dataset):
    df, cfg = synthetic_dataset
    res1 = run_level_rowwise(df, cfg, rate=20, regressor_name="Ridge", seed=42)
    missing = res1["cells"]["status"].values == MISSING
    df_alt = df.copy()
    df_alt.loc[missing, "f_max"] = 0.0
    res2 = run_level_rowwise(df_alt, cfg, rate=20, regressor_name="Ridge", seed=42)
    assert np.array_equal(res1["theta"], res2["theta"])


def test_6_deterministic_reproducibility(synthetic_dataset):
    df, cfg = synthetic_dataset
    res1 = run_level_rowwise(df, cfg, rate=20, regressor_name="Ridge", seed=42)
    res2 = run_level_rowwise(df, cfg, rate=20, regressor_name="Ridge", seed=42)
    assert np.array_equal(res1["theta"], res2["theta"])
    assert res1["rmse_col_neutro"] == res2["rmse_col_neutro"]


def test_7_clean_cells_barely_modified(synthetic_dataset):
    df, cfg = synthetic_dataset
    cfg = copy.deepcopy(cfg)
    cfg["rowwise"].update({"noise_rate": 0, "gross_rate": 0})
    res = run_level_rowwise(df, cfg, rate=20, regressor_name="Ridge", seed=42)
    # Remplacer les observees par x_hat donnerait une erreur de l'ordre de rmse_miss_reg
    assert res["rmse_clean_neutro"] < 0.35 * res["rmse_miss_reg"]


def test_8_gross_errors_detected_and_corrected(synthetic_dataset):
    df, cfg = synthetic_dataset
    cfg = copy.deepcopy(cfg)
    cfg["rowwise"].update({"noise_rate": 0, "gross_rate": 5})
    res = run_level_rowwise(df, cfg, rate=20, regressor_name="Ridge", seed=42)
    assert res["auc_detect_F"] > 0.95
    assert res["rmse_corrupt_neutro"] < 0.25 * res["rmse_corrupt_obs"]
