"""
Tables de synthèse du papier 2 à partir de runs.jsonl / baselines.jsonl.

    python scripts/paper2/analyze_campaign.py results/paper2/confirm/main_both

Sorties (dans le même dossier) :
  tableA_point.csv     RMSE régression / scalaire / neutro et gain % par dataset x mécanisme x colonne
  tableB_interval.csv  PICP, MPIW, WIS neutro vs conformes (rang WIS)
  tableC_baselines.csv RMSE des baselines (Mean ... missForest, CQR) sur les mêmes masques
  tests.txt            Wilcoxon unilatéral par dataset (gain RMSE > 0) et Friedman des rangs
Les critères de décision H1-H3 doivent être fixés dans PREREGISTRATION_P2.md AVANT la campagne
confirmatoire ; ce script ne fait que les calculer.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, wilcoxon

out = Path(sys.argv[1])
r = pd.read_json(out / "runs.jsonl", lines=True)
if "error" in r:
    print(f"{r.error.notna().sum()} runs en erreur ignorés")
    r = r[r.error.isna()]
r["gain_pct"] = 100 * (r.rmse_imp_reg - r.rmse_imp_neutro) / r.rmse_imp_reg
keys = ["dataset", "mechanism", "column"]

A = r.groupby(keys).agg(rmse_reg=("rmse_imp_reg", "mean"), rmse_scalar=("rmse_imp_scalar", "mean"),
                        rmse_neutro=("rmse_imp_neutro", "mean"), gain_median=("gain_pct", "median"),
                        rho0_share=("shrink_rho", lambda s: float(np.mean(s == 0))), n=("gain_pct", "size"))
A.round(4).to_csv(out / "tableA_point.csv")

B = r.groupby(keys)[["picp_neutro", "picp_conf", "picp_confg", "mpiw_neutro", "mpiw_conf", "mpiw_confg",
                     "wis_neutro", "wis_conf", "wis_confg"]].mean()
B["wis_rank_neutro"] = B[["wis_neutro", "wis_conf", "wis_confg"]].rank(axis=1)["wis_neutro"]
B.round(4).to_csv(out / "tableB_interval.csv")

lines = []
for (d, m), g in r.groupby(["dataset", "mechanism"]):
    x = g.gain_pct.dropna()
    p = wilcoxon(x, alternative="greater").pvalue if len(x) > 10 and np.any(x != 0) else np.nan
    lines.append(f"{d:16s} {m:5s} gain médian {x.median():+.2f} %  Wilcoxon p = {p:.4g}  (n = {len(x)})")
rk = r.groupby(keys + ["missing_percent", "regressor", "seed"])[["rmse_imp_reg", "rmse_imp_scalar", "rmse_imp_neutro"]].mean().dropna()
if len(rk) > 5:
    f = friedmanchisquare(*rk.T.values)
    lines.append(f"Friedman (reg, scalaire, neutro) : p = {f.pvalue:.3g} ; rangs moyens "
                 f"{rk.rank(axis=1).mean().round(2).to_dict()}")
(out / "tests.txt").write_text("\n".join(lines), encoding="utf-8")
print("\n".join(lines))

bp = out / "baselines.jsonl"
if bp.exists():
    b = pd.read_json(bp, lines=True)
    b = b[b.get("status", "ok") == "ok"] if "status" in b else b
    C = b.pivot_table(index=keys, columns="method", values="rmse", aggfunc="mean")
    C["RNIS_neutro"] = A["rmse_neutro"]
    C["RNIS_reg"] = A["rmse_reg"]
    C.round(4).to_csv(out / "tableC_baselines.csv")
    print(C.round(3).to_string())
