"""
tests/test_revision_v2.py
Tests unitaires des méthodes de la révision v2 (D5, D6–D12, D13, D14, D17) sur des données synthétiques.
"""
import numpy as np
import pandas as pd
import pytest

from rnis.core.neutro_protocol import fitness, interval_metrics, assign_groups, quantile_edges, ga_fit, centre_fitness
from rnis.revision.leakage import leakage_check
from rnis.revision import baselines as B
from rnis.revision.mechanisms import missing_mask, intercept_for_rate, mar_driver
from rnis.revision.diagnostics import heterogeneity_diagnostics
from rnis.revision.regressors import tuned_regressor, GRIDS


@pytest.fixture(scope="module")
def split():
    """Variable positive hétéroscédastique (erreur multiplicative) : fit / val / test."""
    rng = np.random.default_rng(42)
    n = 1500
    X = rng.normal(0, 1, (n, 3))
    mu = np.exp(1.0 + 0.4 * X[:, 0] + 0.3 * X[:, 1])
    x = mu * np.exp(rng.normal(0, 0.15, n))
    i = rng.permutation(n)
    f, v, t = i[:800], i[800:1100], i[1100:]
    return X[f], x[f], X[v], x[v], X[t], x[t]


def _groups(x_hat_val, x_hat_test, K=5):
    e = quantile_edges(x_hat_val, K)
    return assign_groups(x_hat_val, e), assign_groups(x_hat_test, e)


# ---------------- D5 ----------------
def test_leakage_linear_sum_found():
    rng = np.random.default_rng(0)
    n = 500
    df = pd.DataFrame({"a": rng.normal(size=n), "b": rng.normal(size=n), "f": rng.normal(size=n)})
    df["y"] = df.a + 2 * df.f + rng.normal(0, .5, n)
    df["leak"] = df.y - df.b                       # y = leak + b exactement
    df["clone"] = df.f * 3 + 1e-4 * rng.normal(size=n)   # |r(clone, f_max)| > 0,98
    kept, log = leakage_check(df, "y", "f")
    dropped = {l["column"] for l in log}
    assert dropped == {"leak", "clone"}
    assert "b" in kept and "a" in kept


def test_leakage_extended_product_and_bijection():
    rng = np.random.default_rng(1)
    n = 600
    f = rng.uniform(1, 3, n)
    rate = rng.uniform(100, 300, n)
    cat = rng.integers(0, 6, n)
    df = pd.DataFrame({"f": f, "rate": rate, "prod": 2 * f * rate, "z": rng.normal(size=n)})
    df["y"] = 5 * f + df.z + rng.normal(0, .3, n)
    _, log = leakage_check(df, "y", "f")
    assert not log                                  # les règles linéaires ne voient pas le produit
    _, log = leakage_check(df, "y", "f", extended=True)
    assert {l["column"] for l in log} == {"prod"}
    # bijection catégorielle non ordonnée
    perm = np.array([3, 0, 5, 1, 4, 2])
    df2 = pd.DataFrame({"f": (cat + 1).astype(float), "code": perm[cat], "z": rng.normal(size=n)})
    df2["y"] = df2.f + df2.z
    _, log = leakage_check(df2, "y", "f", extended=True)
    assert {l["column"] for l in log} == {"code"}


# ---------------- D6–D8 ----------------
def test_mice_pi_shapes_and_order(split):
    Xf, xf, _, _, Xt, xt = split
    p, lo, hi = B.mice_pi(Xf, xf, Xt[:100], seed=42, m=5)
    assert p.shape == lo.shape == hi.shape == (100,)
    assert np.all(lo <= p + 1e-9) and np.all(p <= hi + 1e-9)
    p2, _, _ = B.mice_pi(Xf, xf, Xt[:100], seed=42, m=5)
    np.testing.assert_array_equal(p, p2)


def test_fast_paths_match_iterative_imputer(split):
    """Chemins rapides (une variable masquée) = IterativeImputer complet : exact pour missForest, en loi pour MICE."""
    Xf, xf, _, _, Xt, xt = split
    a = B.missforest(Xf[:300], xf[:300], Xt[:50], seed=42, n_estimators=20, max_iter=2, fast=True)
    b = B.missforest(Xf[:300], xf[:300], Xt[:50], seed=42, n_estimators=20, max_iter=2, fast=False)
    np.testing.assert_allclose(a, b, rtol=1e-10)
    pf, lof, hif = B.mice_pi(Xf, xf, Xt[:200], seed=42, m=20, fast=True)
    ps, los, his = B.mice_pi(Xf, xf, Xt[:200], seed=42, m=20, fast=False)
    sd = np.mean(hif - lof)
    assert np.mean(np.abs(pf - ps)) < 0.25 * sd and abs(np.mean(hif - lof) - np.mean(his - los)) < 0.25 * sd


@pytest.mark.parametrize("fn", ["missforest", "knn"])
def test_point_imputers_beat_mean(split, fn):
    Xf, xf, _, _, Xt, xt = split
    pred = B.missforest(Xf, xf, Xt, seed=42, n_estimators=30, max_iter=3) if fn == "missforest" else B.knn_impute(Xf, xf, Xt)
    assert pred.shape == xt.shape
    assert np.sqrt(np.mean((xt - pred) ** 2)) < np.sqrt(np.mean((xt - xf.mean()) ** 2))


# ---------------- D9 ----------------
def test_cqr_coverage(split):
    Xf, xf, Xv, xv, Xt, xt = split
    lo, hi, Q = B.cqr(Xf, xf, Xv, xv, Xt, seed=42, n_estimators=100)
    picp = np.mean((xt >= lo) & (xt <= hi))
    assert 0.83 <= picp <= 0.97


# ---------------- D10 ----------------
def test_eq_group_is_winkler_optimal_on_V(split):
    """Le quantile 0,90 PONDÉRÉ par |x_hat| minimise le Winkler de x_hat ± h|x_hat| dans chaque groupe de V."""
    Xf, xf, Xv, xv, Xt, xt = split
    from sklearn.linear_model import LinearRegression
    m = LinearRegression().fit(Xf, xf)
    xh = m.predict(Xv)
    g, _ = _groups(xh, m.predict(Xt))
    h = B.eq_group_halfwidth(xh, xv, g, 5, weighted=True)
    for k in range(5):
        s = g == k
        def wis(hk):
            half = hk * np.abs(xh[s])
            return interval_metrics(xv[s], xh[s] - half, xh[s] + half, 0.90)[2]
        best = wis(h[k])
        for d in (0.9, 0.95, 1.05, 1.1):
            assert best <= wis(h[k] * d) + 1e-9


def test_eq_group_unweighted_matches_numpy_and_weighted_when_scale_constant():
    rng = np.random.default_rng(7)
    xh = np.full(400, 5.0)
    xv = xh + rng.normal(0, 1, 400)
    g = np.repeat([0, 1], 200)
    hu = B.eq_group_halfwidth(xh, xv, g, 2)
    hw = B.eq_group_halfwidth(xh, xv, g, 2, weighted=True)
    np.testing.assert_allclose(hu, hw)
    np.testing.assert_allclose(hu[0], np.quantile(np.abs(xv[:200] - 5) / 5, 0.9, method="higher"))


# ---------------- D11 ----------------
def test_scalar_shrinkage_recovers_bias():
    rng = np.random.default_rng(3)
    xh = rng.uniform(1, 10, 1000)
    xt = 1.1 * xh + rng.normal(0, 0.05, 1000)
    g = assign_groups(xh, quantile_edges(xh, 5))
    rho, c = B.scalar_shrinkage(xh, xt, g, 5, seed=42)
    assert rho == 1.0 and np.allclose(c, 1.1, atol=0.01)
    # sans biais : le rétrécissement n'a rien à gagner, rho reste dans la grille
    rho0, _ = B.scalar_shrinkage(xh, xh + rng.normal(0, 1, 1000), g, 5, seed=42)
    assert rho0 in (0.0, 0.25, 0.5, 0.75, 1.0)


# ---------------- D12 ----------------
def test_closed_form_shift_and_lbfgs(split):
    rng = np.random.default_rng(4)
    xh = rng.uniform(1, 10, 900)
    g = assign_groups(xh, quantile_edges(xh, 3))
    true_s = np.array([0.05, -0.03, 0.08])
    xt = xh * (1 + true_s[g])
    np.testing.assert_allclose(B.closed_form_shift(xh, xt, g, 3, lam=0.0), true_s, atol=1e-10)
    lam = B.ridge_lambda_equiv(xh, xt, 3, eta=0.01)
    assert lam > 0 and np.all(np.abs(B.closed_form_shift(xh, xt, g, 3, lam)) <= np.abs(true_s) + 1e-12)

    # L-BFGS-B sur l'objectif Winkler : I dans [0, 1], pas pire que le point de départ
    xt2 = xh * np.exp(rng.normal(0, 0.05, 900))
    obj = lambda th: fitness(th, xh, xt2, g, 3, lam=0.2, width_mode="winkler", weights=(0.1, 1.0, 0.1))
    tif0 = np.zeros(9); tif0[1::3] = 0.5
    th, sec = B.lbfgs_width(tif0, 3, obj)
    I = th.reshape(3, 3)[:, 1]
    assert np.all((I >= 0) & (I <= 1)) and obj(th) <= obj(tif0) + 1e-12 and sec >= 0


# ---------------- D14 ----------------
@pytest.mark.parametrize("mech", ["MCAR", "MAR", "MNAR"])
@pytest.mark.parametrize("rate", [10, 30, 50, 70])
def test_mechanism_rate(mech, rate):
    rng = np.random.default_rng(42)
    z = np.random.default_rng(0).gamma(2, 1, 20000)
    m = missing_mask(len(z), rate, rng, mech, z=None if mech == "MCAR" else z)
    assert abs(m.mean() - rate / 100) < 0.015
    if mech != "MCAR":
        assert z[m].mean() > z[~m].mean()           # pente +2 : les grandes valeurs manquent plus


def test_mar_driver_excludes_target():
    rng = np.random.default_rng(0)
    f = rng.normal(size=300)
    df = pd.DataFrame({"f": f, "y": f * 2, "a": f + rng.normal(0, .3, 300), "b": rng.normal(size=300)})
    assert mar_driver(df, "f", "y") == "a"


# ---------------- D17 ----------------
def test_diagnostics_detect_heteroscedasticity():
    rng = np.random.default_rng(5)
    xh = rng.uniform(1, 10, 2000)
    g = assign_groups(xh, quantile_edges(xh, 5))
    het = heterogeneity_diagnostics(xh, xh * np.exp(rng.normal(0, .2, 2000)), g, 5)
    hom = heterogeneity_diagnostics(xh, xh + rng.normal(0, 1, 2000), g, 5)
    assert het["D_het"] > 0.3 > abs(hom["D_het"])
    assert het["D_ratio"] > 3 and 0.7 < hom["D_ratio"] < 1.4


# ---------------- D13 ----------------
def test_tuned_ridge_params_in_grid(split):
    Xf, xf, *_ = split
    m, p = tuned_regressor("Ridge", Xf, xf, seed=42)
    assert p["alpha"] in GRIDS["Ridge"]["alpha"]


# ---------------- D3 : préparation commune ----------------
def test_prepare_encoding_fmax_and_exclusion():
    from rnis.revision.datasets import prepare
    rng = np.random.default_rng(0)
    n = 800
    df = pd.DataFrame({"a": rng.normal(size=n), "b": rng.normal(size=n), "c": rng.normal(size=n),
                       "small": rng.choice(list("xyz"), n), "big": rng.choice([f"k{i}" for i in range(30)], n)})
    df["y"] = 3 * df.a + df.b + rng.normal(0, .5, n)
    out, card, _ = prepare(df, "y", name="toy")
    assert card["f_max"] == "a" and card["excluded"] == "non"
    assert "big" not in out.columns and {"small_x", "small_y", "small_z"} <= set(out.columns)
    _, card_small, _ = prepare(df.iloc[:300], "y", name="toy_small")
    assert card_small["excluded"] == "oui" and "n < 500" in card_small["reason"]
    df2 = df.copy(); df2.loc[:5, "a"] = np.nan
    _, card_na, _ = prepare(df2, "y", fmax="a", name="toy_na")
    assert "manquantes natives" in card_na["reason"]
