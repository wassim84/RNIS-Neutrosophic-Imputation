import numpy as np
import pandas as pd
import pytest

from rnis.paper2.missingness import mask_probabilities, simulate_masks
from rnis.paper2.registry import DatasetSpec, list_specs, load_spec
from rnis.paper2.splits import holdout, inner_folds, outer_split


@pytest.fixture
def df():
    rng = np.random.default_rng(42)
    n = 4000
    x = rng.normal(size=n)
    d = pd.DataFrame({"f": x, "drv": x + rng.normal(size=n), "y": 2 * x + rng.normal(size=n),
                      "g": rng.integers(0, 40, n), "t": np.arange(n)})
    d.loc[rng.random(n) < 0.1, "f"] = np.nan  # NA réels
    return d


@pytest.mark.parametrize("mech", ["MCAR", "MAR", "MNAR"])
@pytest.mark.parametrize("rate", [10, 40, 70])
def test_rate_is_calibrated(df, mech, rate):
    idx = np.arange(len(df))
    m = simulate_masks(df, idx, ["f"], mech, rate, np.random.default_rng(42), {"f": "drv"})["f"]
    elig = df["f"].notna().to_numpy()
    assert not m[~elig].any()                       # un NA réel n'est jamais « masqué »
    assert abs(m[elig].mean() - rate / 100) < 0.03  # taux atteint à ~3 points près


def test_mnar_masks_large_values(df):
    idx = np.arange(len(df))
    m = simulate_masks(df, idx, ["f"], "MNAR", 30, np.random.default_rng(42))["f"]
    f = df["f"].to_numpy()
    assert np.nanmean(f[m]) > np.nanmean(f[~m & np.isfinite(f)]) + 0.5


def test_probabilities_mean():
    z = np.random.default_rng(0).normal(size=1000)
    for mech in ("MAR", "MNAR"):
        p = mask_probabilities(mech, 1000, 0.5, driver=z, self_values=z)
        assert abs(p.mean() - 0.5) < 1e-6


def test_group_split_has_no_shared_group(df):
    spec = DatasetSpec(name="x", domain="", csv="", target="y", masked_features=["f"], split_mode="group", group_col="g")
    tr, te = outer_split(df, spec, 42)
    assert not set(df.loc[tr, "g"]) & set(df.loc[te, "g"])
    for a, b in inner_folds(df, tr, spec, 42, 5):
        assert not set(df.loc[tr[a], "g"]) & set(df.loc[tr[b], "g"])


def test_chrono_split_never_trains_on_future(df):
    spec = DatasetSpec(name="x", domain="", csv="", target="y", masked_features=["f"], split_mode="chrono", time_col="t")
    tr, te = outer_split(df, spec, 42)
    assert df.loc[tr, "t"].max() < df.loc[te, "t"].min()
    a, b = holdout(df, tr, spec, 42, 0.2)
    assert df.loc[a, "t"].max() < df.loc[b, "t"].min()
    for x, y in inner_folds(df, tr, spec, 42, 5):
        assert df.loc[tr[x], "t"].max() < df.loc[tr[y], "t"].min()


def test_all_specs_load():
    names = list_specs()
    assert len(names) >= 8
    for n in names:
        s = load_spec(n)
        assert s.fmax == s.masked_features[0] and s.target not in s.masked_features
        if s.split_mode == "group":
            assert s.group_col
        if s.split_mode == "chrono":
            assert s.time_col
        for c in s.masked_features:
            assert c in s.mar_driver and s.mar_driver[c] not in s.masked_features


def test_leakage_flags_exact_combination():
    from rnis.paper2.leakage import check
    rng = np.random.default_rng(42)
    n = 500
    a, b, c = rng.normal(size=(3, n))
    d = pd.DataFrame({"a": a, "b": b, "c": c, "tot": a + b + 0.0 * c, "y": a + b + rng.normal(size=n)})
    spec = DatasetSpec(name="x", domain="", csv="", target="y", masked_features=["tot"])
    r = check(d, spec)
    assert r["fmax"] != "tot" and any("fmax_combo" in f for f in r["flags"]["tot"])


def test_asymmetric_rates_per_column():
    from rnis.paper2.protocol import build_scenario, parse_rates, rate_label
    rng = np.random.default_rng(1)
    n = 6000
    d = pd.DataFrame({"a": rng.normal(size=n), "b": rng.normal(size=n), "x": rng.normal(size=n), "y": rng.normal(size=n)})
    spec = DatasetSpec(name="x", domain="", csv="", target="y", masked_features=["a", "b"])
    sc = build_scenario(d, spec, {}, "10:30", "MCAR", 42)
    assert abs(sc.mask_tr["a"].mean() - 0.10) < 0.02 and abs(sc.mask_tr["b"].mean() - 0.30) < 0.02
    assert abs(sc.mask_te["a"].mean() - 0.10) < 0.03 and abs(sc.mask_te["b"].mean() - 0.30) < 0.03
    assert parse_rates(30, 2) == [30.0, 30.0] and rate_label((10, 30)) == "10:30" and rate_label(30) == 30
    with pytest.raises(ValueError):
        parse_rates("10:20:30", 2)
