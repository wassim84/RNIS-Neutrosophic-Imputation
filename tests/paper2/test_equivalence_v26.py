"""
Le protocole du papier 2, réduit au cas v2.6 (1 feature, MCAR, split aléatoire, pas de NA réel),
doit redonner exactement les chiffres de neutro_protocol.run_level (branche h1-decoupled-cv).
Garantit que les nouveaux résultats restent comparables à ceux du papier v2.6.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from rnis.core.neutro_protocol import run_level
from rnis.paper2.protocol import run_level_multi
from rnis.paper2.registry import DatasetSpec

REPO = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def setup():
    cfg = json.load(open(REPO / "configs" / "config_h1.json"))
    cfg["ga"].update(population_size=8, generations=3)
    cfg["feature_selection"]["enabled"] = False
    df = pd.read_csv(REPO / "data" / "Concrete_numeric.csv").sample(400, random_state=42).reset_index(drop=True)
    df["cement"] = df["cement"].astype(float)
    cfg.update(target_main="strength", feature_max_corr="cement", drop_columns=[])
    spec = DatasetSpec(name="Concrete", domain="test", csv="", target="strength", masked_features=["cement"])
    return df, cfg, spec


@pytest.mark.parametrize("reg,rate", [("Ridge", 30), ("DecisionTree", 70)])
def test_same_numbers_as_v26(setup, reg, rate):
    df, cfg, spec = setup
    old = run_level(df, cfg, rate=rate, regressor_name=reg, seed=42)
    new = run_level_multi(df, spec, cfg, rate, "MCAR", reg, seed=42)[0]
    for k in ["rmse_imp_reg", "rmse_imp_scalar", "rmse_imp_neutro", "picp_neutro", "wis_neutro",
              "wis_conf", "wis_confg", "shrink_rho", "K", "rmse_target_base", "rmse_target_neutro"]:
        assert np.isclose(old[k], new[k], rtol=1e-9, atol=1e-12), (k, old[k], new[k])
