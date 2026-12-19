"""
tests/test_neutro_protocol.py
=============================
Unit and integrity tests for the leakage-free neutrosophic protocol (Phase 2).
Covers the 9 required tests:
1. Chromosome length = 3*K for rate = 10, 40, 70.
2. Balance of quantile_edges and assign_groups on s = np.arange(1000), and out-of-range behaviour.
3. Exact neutro_bounds, and centre = x_hat, width = 0 with T = I = F = 0.
4. Permuting y changes neither theta_star nor rmse_imp_neutro.
5. Setting the test f_max to NaN before step g does not change theta_star.
6. Only the missing test rows are modified (observed rows bit-for-bit equal).
7. Deterministic reproducibility with seed = 42.
8. Placebo: |rmse_neutro - rmse_reg| / rmse_reg < 0.02 for every rate from 10 to 70 %.
9. grouping_score(mode="uncertainty") raises ValueError for LinearRegression.
"""

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

from rnis.core.neutro_protocol import (
    quantile_edges,
    assign_groups,
    neutro_bounds,
    decode,
    fitness,
    ga_fit,
    grouping_score,
    scalar_calibration,
    run_level,
    ALPHA,
    BETA,
    GAMMA
)


@pytest.fixture
def synthetic_dataset():
    """Create a synthetic dataset for the protocol tests."""
    rng = np.random.default_rng(42)
    n = 2000
    X0 = rng.normal(5, 1, n)
    X1 = rng.normal(3, 1, n)
    X2 = rng.normal(2, 0.5, n)
    f_max = 2.0 * X0 + 1.5 * X1 + 0.5 * X2 + rng.normal(0, 0.5, n)
    y = 10.0 * f_max + rng.normal(0, 1, n)
    df = pd.DataFrame({'X0': X0, 'X1': X1, 'X2': X2, 'f_max': f_max, 'y': y})
    cfg = {
        'target_main': 'y',
        'feature_max_corr': 'f_max',
        'grouping': {'n_clusters': 3, 'score': 'imputed', 'min_per_group': 30, 'k_grid': [2, 3, 4]},
        'val_frac': 0.2,
        'fitness': {'target_coverage': 0.9, 'lambda': 1.0, 'eta': 0.01},
        'ga': {'population_size': 30, 'generations': 25, 'crossover_prob': 0.5, 'mutation_rate': 0.02, 'tournament_k': 3, 'sigma': 0.1},
        'feature_selection': {'enabled': False}
    }
    return df, cfg


def test_1_chromosome_length_3k(synthetic_dataset):
    """
    Test 1: the chromosome length is 3*K for rate = 10, 40 and 70.
    """
    df, cfg = synthetic_dataset
    K = cfg.get("grouping", {}).get("n_clusters", 3)
    for rate in [10, 40, 70]:
        res = run_level(df, cfg, rate=rate, regressor_name="Ridge", seed=42)
        assert len(res["best_chrom"]) == 3 * K, f"Expected length {3 * K}, got {len(res['best_chrom'])}"
        assert len(res["theta_star"]) == 3 * K


def test_2_assign_groups_quantile_edges():
    """
    Test 2: assign_groups(quantile_edges(s, 5)) gives 5 groups whose sizes differ
    by at most 1 on s = np.arange(1000). A score below q_0 goes to group 0, a score
    above q_K goes to group K-1.
    """
    s = np.arange(1000)
    edges = quantile_edges(s, 5)
    groups = assign_groups(s, edges)
    counts = np.bincount(groups, minlength=5)
    assert np.max(counts) - np.min(counts) <= 1, f"Group size difference > 1: {counts}"

    # A score below q_0 goes to group 0
    under_q0 = np.array([-10.0, -0.01, -100.0])
    g_under = assign_groups(under_q0, edges)
    assert np.all(g_under == 0), f"Scores below q_0 must be in group 0, got {g_under}"

    # A score above q_K goes to group K-1 (here 4)
    above_qK = np.array([1000.5, 9999.0, 50000.0])
    g_above = assign_groups(above_qK, edges)
    assert np.all(g_above == 4), f"Scores above q_K must be in group 4, got {g_above}"


def test_3_neutro_bounds_exact_and_zero():
    """
    Test 3: neutro_bounds(100, 0.8, 0.5, 0.3) returns (105.0, 100.0, 110.0).
    With T = I = F = 0: centre = x_hat and width = 0.
    """
    center, lo, hi = neutro_bounds(100.0, 0.8, 0.5, 0.3, a=0.1, b=0.1, g=0.1)
    assert np.isclose(center, 105.0), f"Expected center=105.0, got {center}"
    assert np.isclose(lo, 100.0), f"Expected lo=100.0, got {lo}"
    assert np.isclose(hi, 110.0), f"Expected hi=110.0, got {hi}"

    # With T = I = F = 0: centre = x_hat and width = 0
    center_zero, lo_zero, hi_zero = neutro_bounds(142.75, 0.0, 0.0, 0.0, a=0.1, b=0.1, g=0.1)
    assert np.isclose(center_zero, 142.75)
    assert np.isclose(hi_zero - lo_zero, 0.0)
    assert np.isclose(lo_zero, 142.75)
    assert np.isclose(hi_zero, 142.75)


def test_4_permuting_y_does_not_affect_imputation(synthetic_dataset):
    """
    Test 4: permuting y changes neither theta_star nor the imputation metrics.
    """
    df, cfg = synthetic_dataset
    res1 = run_level(df, cfg, rate=20, regressor_name="Ridge", seed=42)

    df_perm = df.copy()
    rng = np.random.default_rng(999)
    df_perm["y"] = rng.permutation(df_perm["y"].values)

    res2 = run_level(df_perm, cfg, rate=20, regressor_name="Ridge", seed=42)

    assert np.array_equal(res1["theta_star"], res2["theta_star"]), "theta_star must be identical after permuting y"
    assert np.isclose(res1["rmse_imp_neutro"], res2["rmse_imp_neutro"]), "rmse_imp_neutro must be identical"


def test_5_test_fmax_nan_before_eval(synthetic_dataset):
    """
    Test 5: replacing the true test f_max by NaN before step g does not change theta_star.
    """
    df, cfg = synthetic_dataset
    res_normal = run_level(df, cfg, rate=20, regressor_name="Ridge", seed=42)

    indices = np.arange(len(df))
    _, test_idx = train_test_split(indices, test_size=0.25, random_state=42)

    df_nan = df.copy()
    df_nan.loc[test_idx, "f_max"] = np.nan

    res_nan = run_level(df_nan, cfg, rate=20, regressor_name="Ridge", seed=42)

    assert np.array_equal(res_normal["theta_star"], res_nan["theta_star"]), (
        "theta_star must be identical even if the test f_max is set to NaN before step g"
    )


def test_6_only_missing_test_rows_modified(synthetic_dataset):
    """
    Test 6: only the missing test rows are modified.
    The observed values stay bit-for-bit equal.
    """
    df, cfg = synthetic_dataset
    res = run_level(df, cfg, rate=30, regressor_name="Ridge", seed=42)

    fmax_test = res["fmax_test_neutro"]
    test_obs_idx = res["test_obs_idx"]
    test_missing_idx = res["test_missing_idx"]

    obs_original = df.loc[test_obs_idx, "f_max"].values
    obs_test_out = fmax_test.loc[test_obs_idx].values
    assert np.array_equal(obs_original, obs_test_out), "The observed test rows must stay bit-for-bit equal"

    miss_original = df.loc[test_missing_idx, "f_max"].values
    miss_test_out = fmax_test.loc[test_missing_idx].values
    assert not np.array_equal(miss_original, miss_test_out), "The missing rows must be modified"


def test_7_deterministic_reproducibility(synthetic_dataset):
    """
    Test 7: two runs with seed = 42 give an identical theta_star.
    """
    df, cfg = synthetic_dataset
    res1 = run_level(df, cfg, rate=20, regressor_name="Ridge", seed=42)
    res2 = run_level(df, cfg, rate=20, regressor_name="Ridge", seed=42)

    assert np.array_equal(res1["theta_star"], res2["theta_star"]), "theta_star must be identical between two runs"
    assert np.isclose(res1["rmse_imp_neutro"], res2["rmse_imp_neutro"])
    assert np.isclose(res1["picp_neutro"], res2["picp_neutro"])


def test_8_placebo_synthetic():
    """
    Test 8: placebo: on a synthetic dataset where f_max = g(features) + independent homoscedastic noise,
    at every rate from 10 to 70 %, |rmse_neutro - rmse_regression| / rmse_regression < 0.02.
    """
    rng = np.random.default_rng(42)
    n = 6000
    X0 = rng.normal(5, 0.5, n)
    X1 = rng.normal(5, 0.5, n)
    sigma = 0.6 / 1.644853
    f_max = X0 + X1 + rng.normal(0, sigma, n)
    y = 2.0 * f_max + rng.normal(0, 1, n)
    df_syn = pd.DataFrame({'X0': X0, 'X1': X1, 'f_max': f_max, 'y': y})
    cfg_syn = {
        'target_main': 'y',
        'feature_max_corr': 'f_max',
        'grouping': {'n_clusters': 2, 'score': 'imputed', 'min_per_group': 30},
        'val_frac': 0.2,
        'fitness': {'target_coverage': 0.9, 'lambda': 1.0, 'eta': 0.01},
        'ga': {'population_size': 40, 'generations': 60, 'crossover_prob': 0.5, 'mutation_rate': 0.03, 'tournament_k': 3, 'sigma': 0.1},
        'feature_selection': {'enabled': False}
    }

    rates = [10, 20, 30, 40, 50, 60, 70]
    for rate in rates:
        res = run_level(df_syn, cfg_syn, rate=rate, regressor_name="Ridge", seed=42)
        rmse_reg = res["rmse_imp_reg"]
        rmse_neutro = res["rmse_imp_neutro"]
        rel_diff = abs(rmse_neutro - rmse_reg) / rmse_reg
        assert rel_diff < 0.02, (
            f"Rate {rate}%: relative difference {rel_diff:.4f} >= 0.02 (reg={rmse_reg:.4f}, neutro={rmse_neutro:.4f})"
        )


def test_9_grouping_score_uncertainty_linear_regression():
    """
    Test 9: grouping_score(..., mode='uncertainty') raises a ValueError for LinearRegression.
    """
    model = LinearRegression()
    X = np.random.randn(20, 5)
    with pytest.raises(ValueError) as excinfo:
        grouping_score(model, X, mode="uncertainty")
    assert "uncertainty" in str(excinfo.value).lower()


def test_10_conformal_quantile_and_interval_metrics():
    from rnis.core.neutro_protocol import conformal_quantile, interval_metrics
    scores = np.arange(1, 11, dtype=float)
    # n = 10, coverage 0.9 -> level ceil(11 * 0.9) / 10 = 1.0 -> max score
    assert conformal_quantile(scores, 0.9) == 10.0
    x = np.array([0.0, 1.0, 2.0, 5.0])
    lo, hi = np.array([-1.0, 0.0, 0.0, 0.0]), np.array([1.0, 2.0, 3.0, 4.0])
    picp, mpiw, wis = interval_metrics(x, lo, hi, coverage=0.9)
    assert picp == 0.75
    assert np.isclose(mpiw, 2.75)
    assert np.isclose(wis, 2.75 + (2.0 / 0.1) * 1.0 / 4)


def test_11_drop_columns_removes_feature(synthetic_dataset):
    df, cfg = synthetic_dataset
    extra = df.columns[0] if df.columns[0] not in (cfg["target_main"], cfg["feature_max_corr"]) else df.columns[1]
    cfg2 = dict(cfg, drop_columns=[extra])
    res = run_level(df, cfg2, rate=30, regressor_name="Ridge", seed=42)
    assert np.isfinite(res["rmse_imp_reg"]) and 0.0 <= res["picp_conf"] <= 1.0


def test_12_decoupled_cv_centre_mode(synthetic_dataset):
    """H1: decoupled centre + CV shrinkage, with the Winkler fitness for I; deterministic at seed = 42."""
    df, cfg = synthetic_dataset
    fit = dict(cfg["fitness"], width_mode="winkler", centre_mode="decoupled_cv")
    fit["lambda"] = 0.2
    cfg2 = dict(cfg, fitness=fit)
    r1 = run_level(df, cfg2, rate=30, regressor_name="Ridge", seed=42)
    r2 = run_level(df, cfg2, rate=30, regressor_name="Ridge", seed=42)
    assert r1["shrink_rho"] in (0.0, 0.25, 0.5, 0.75, 1.0)
    assert np.array_equal(r1["theta_star"], r2["theta_star"])
    assert np.isfinite(r1["rmse_imp_neutro"]) and 0.0 <= r1["picp_neutro"] <= 1.0
    # default mode unchanged: joint, rho = 1
    assert run_level(df, cfg, rate=30, regressor_name="Ridge", seed=42)["shrink_rho"] == 1.0


def test_13_unknown_centre_mode_raises(synthetic_dataset):
    df, cfg = synthetic_dataset
    cfg2 = dict(cfg, fitness=dict(cfg["fitness"], centre_mode="bogus"))
    with pytest.raises(ValueError):
        run_level(df, cfg2, rate=30, regressor_name="Ridge", seed=42)
