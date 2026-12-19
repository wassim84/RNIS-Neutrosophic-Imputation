"""
datasets.py — dataset definitions for the v2 revision (D3, D4) and the 7 original datasets.

ORIGINAL: the 7 datasets of the current campaign (files in data/), with the columns already dropped.
EXTRA_D4: the six datasets added by directive D4 (OpenML / UCI download required).
"""
ORIGINAL = {
    "LifeStyle": dict(path="data/Life_Style_Data_numeric.csv", target="Calories_Burned",
                      fmax="Session_Duration (hours)", drop=["cal_balance", "expected_burn"]),
    "Concrete": dict(path="data/Concrete_numeric.csv", target="strength", fmax="cement", drop=[]),
    "Wine_white": dict(path="data/Wine_white_numeric.csv", target="quality", fmax="alcohol", drop=[]),
    "Wine_red": dict(path="data/Wine_red_numeric.csv", target="quality", fmax="alcohol", drop=[]),
    "Abalone": dict(path="data/Abalone_numeric.csv", target="Rings", fmax="Shell_weight", drop=[]),
    "California_5k": dict(path="data/California_Housing_numeric.csv", target="median house value",
                          fmax="median_income", drop=[], sub=5000),
    "Adult": dict(path="data/adult_numeric.csv", target="income", fmax="education.num", drop=["education"]),
}


# ---------------------------------------------------------------------------
# Common preparation rules (D3)
# ---------------------------------------------------------------------------
import numpy as np
import pandas as pd

MAX_ROWS = 20_000
MIN_ROWS = 500
MIN_NUMERIC = 3
MAX_LEVELS = 10


def encode_categoricals(df, target, max_levels=MAX_LEVELS):
    """One-hot encode categoricals with <= 10 levels, drop the others (the target is left untouched)."""
    cat = [c for c in df.columns if c != target and not pd.api.types.is_numeric_dtype(df[c])]
    small = [c for c in cat if df[c].nunique(dropna=True) <= max_levels]
    big = [c for c in cat if c not in small]
    out = df.drop(columns=big)
    out = pd.get_dummies(out, columns=small, dtype=float)
    return out, big


def fmax_rule(df, target):
    """f_max = numeric variable with the largest |Pearson r| with the target."""
    num = df.select_dtypes(include=[np.number]).drop(columns=[target])
    num = num.loc[:, num.std() > 0]
    r = num.corrwith(df[target]).abs()
    return r.idxmax(), float(r.max())


def subsample(df, max_rows=MAX_ROWS, seed=42):
    return df.sample(n=max_rows, random_state=seed).reset_index(drop=True) if len(df) > max_rows else df.reset_index(drop=True)


def prepare(df, target, fmax=None, drop=(), name=None, extended_leakage=False):
    """
    Applies, in order: declared drops, encoding, the f_max rule, the leakage check (D5),
    then the D3 exclusion rules. Returns (prepared df or None, descriptive card, leakage log).
    """
    from rnis.revision.leakage import leakage_check
    df = df.drop(columns=[c for c in drop if c in df.columns])
    df, dropped_cat = encode_categoricals(df, target)
    df = df.dropna(subset=[target])
    if fmax is None:
        fmax, r = fmax_rule(df, target)
    else:
        r = float(abs(df[fmax].corr(df[target])))
    card = dict(dataset=name, n=len(df), p=df.shape[1] - 1, f_max=fmax, r=r, dropped_categorical=";".join(dropped_cat))
    reasons = []
    if df[fmax].isna().any():
        reasons.append("f_max has native missing values")
    df_c = df.dropna()   # the protocol does its own masking: rows with native NAs outside f_max are removed
    kept, log = leakage_check(df_c, target, fmax, dataset=name, extended=extended_leakage)
    df_c = df_c[kept]
    n_num = df_c.drop(columns=[target]).select_dtypes(include=[np.number]).shape[1] - 1  # hors f_max
    if len(df_c) < MIN_ROWS:
        reasons.append(f"n < {MIN_ROWS}")
    if n_num < MIN_NUMERIC:
        reasons.append(f"fewer than {MIN_NUMERIC} numeric variables after D5")
    card.update(n_after=len(df_c), p_after=df_c.shape[1] - 1, leakage_dropped=";".join(l["column"] for l in log),
                fmax_positive=bool((df_c[fmax] > 0).all()), fmax_skew=float(df_c[fmax].skew()),
                excluded="yes" if reasons else "no", reason="; ".join(reasons))
    return (None if reasons else subsample(df_c)), card, log


# ---------------------------------------------------------------------------
# D3: OpenML-CTR23 suite (study 353) — requires the openml package and access to openml.org
# ---------------------------------------------------------------------------
def load_ctr23(extended_leakage=False):
    """
    Equivalent of task.get_X_and_y(): metadata from the OpenML API, data in parquet format
    (data.openml.org). Columns ignored by OpenML (identifiers, "ignore_attribute") are removed.
    """
    import openml
    suite = openml.study.get_suite(353)
    data, cards, logs = {}, [], []
    for tid in suite.tasks:
        task = openml.tasks.get_task(tid, download_data=False)
        ds = openml.datasets.get_dataset(task.dataset_id, download_data=False)
        target = task.target_name
        df = _openml_frame(task.dataset_id, ds)
        out, card, log = prepare(df, target, name=ds.name, extended_leakage=extended_leakage)
        card["openml_id"] = task.dataset_id; card["task_id"] = tid
        cards.append(card); logs += log
        if out is not None:
            data[ds.name] = dict(df=out, target=target, fmax=card["f_max"])
    return data, pd.DataFrame(cards), logs


# ---------------------------------------------------------------------------
# D4: six added datasets, with the supervisor's exact parameters
# ---------------------------------------------------------------------------
def _openml_frame(did, ds=None):
    """Download the OpenML parquet file (cached in ~/.cache/rnis_openml) and remove ignored columns."""
    import openml
    from pathlib import Path
    import requests
    ds = ds or openml.datasets.get_dataset(did, download_data=False)
    cache = Path.home() / ".cache" / "rnis_openml"
    cache.mkdir(parents=True, exist_ok=True)
    f = cache / f"{did}.pq"
    if not f.exists():
        r = requests.get(ds._parquet_url, timeout=300)
        r.raise_for_status()
        f.write_bytes(r.content)
    df = pd.read_parquet(f)
    ign = list(ds.ignore_attribute or []) + ([ds.row_id_attribute] if ds.row_id_attribute else [])
    return df.drop(columns=[c for c in ign if c in df.columns])


def _uci_frame(uid):
    from ucimlrepo import fetch_ucirepo
    r = fetch_ucirepo(id=uid)
    return pd.concat([r.data.features, r.data.targets], axis=1)


def load_diamonds():
    df = _openml_frame(42225)
    order = {"cut": ["Fair", "Good", "Very Good", "Premium", "Ideal"],
             "color": ["J", "I", "H", "G", "F", "E", "D"],
             "clarity": ["I1", "SI2", "SI1", "VS2", "VS1", "VVS2", "VVS1", "IF"]}
    for c, lv in order.items():
        df[c] = df[c].astype(str).map({v: i for i, v in enumerate(lv)}).astype(float)
    return dict(df=df.drop(columns=["x", "y", "z"]), target="price", fmax="carat")


def load_ames(trial=1):
    """trial=1: f_max by the rule (OverallQual expected); trial=2: GrLivArea (pre-declared trial)."""
    df = _openml_frame(42165)
    drop = ["Id", "TotalBsmtSF"] + [c for c in df.columns if df[c].isna().any()]
    fmax = None
    if trial == 2:
        drop += ["1stFlrSF", "2ndFlrSF", "LowQualFinSF"]
        fmax = "GrLivArea"
    return dict(df=df.drop(columns=[c for c in set(drop) if c in df.columns]), target="SalePrice", fmax=fmax)


SUPERCOND_PREFIXES = ("wtd_mean_", "wtd_gmean_", "wtd_entropy_", "wtd_range_", "wtd_std_",
                      "mean_", "gmean_", "entropy_", "range_", "std_")


def _supercond_property(col):
    for p in SUPERCOND_PREFIXES:
        if col.startswith(p):
            return col[len(p):]
    return None


def load_superconductivity():
    df = _uci_frame(464)
    target = "critical_temp"
    fmax, _ = fmax_rule(df, target)
    prop = _supercond_property(fmax)
    drop = [c for c in df.columns if c not in (fmax, target) and _supercond_property(c) == prop
            and abs(df[c].corr(df[fmax])) > 0.95]
    return dict(df=df.drop(columns=drop), target=target, fmax=fmax)


def load_seoul_bike():
    df = _uci_frame(560)
    d = pd.to_datetime(df["Date"], dayfirst=True)
    df = df.drop(columns=["Date"]).assign(month=d.dt.month.astype(float), weekday=d.dt.weekday.astype(float))
    target = "Rented Bike Count"
    fmax, _ = fmax_rule(encode_categoricals(df, target)[0], target)
    dew = [c for c in df.columns if c.lower().startswith("dew point")]
    drop = [c for c in dew if abs(df[c].corr(df[fmax])) > 0.95]
    return dict(df=df.drop(columns=drop), target=target, fmax=fmax)


def load_bike_hour():
    df = _uci_frame(275)
    drop = [c for c in ("instant", "dteday", "casual", "registered", "atemp") if c in df.columns]
    return dict(df=df.drop(columns=drop), target="cnt", fmax=None)


def load_ccpp():
    return dict(df=_uci_frame(294), target="PE", fmax=None)


EXTRA_D4 = {
    "Diamonds": load_diamonds,
    "Ames_OverallQual": lambda: load_ames(1),
    "Ames_GrLivArea": lambda: load_ames(2),
    "Superconductivity": load_superconductivity,
    "Seoul_Bike": load_seoul_bike,
    "Bike_Sharing_hour": load_bike_hour,
    "CCPP": load_ccpp,
}
