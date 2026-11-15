"""
Critères H1 pré-déclarés (results/h1_pilot/PREREGISTRATION_H1.md) sur une campagne run_multi_dataset.

Unité d'analyse : la cellule (dataset, régresseur, taux), moyenne sur les seeds.
Gain RMSE (%) = 100 * (rmse_imp_reg - rmse_imp_neutro) / rmse_imp_reg.

  (a) gain médian global > 0 ;
  (b) gain médian > 0 sur >= 5/7 datasets (pré-déclaré) ; 7/7 aussi rapporté ;
  (c) aucune dégradation significative : Wilcoxon bilatéral apparié par dataset (56 cellules), Holm sur 7,
      dégradation si p_Holm < 0.05 et gain médian < 0 ;
  (d) Wilcoxon unilatéral (neutro < regression) sur les 7 moyennes par dataset, + Friedman
      (regression / scalaire / neutro) sur les 7 datasets.

Usage : RESULTS_DIR=results/h1_confirm [BASELINE_DIR=results/width_term] python scripts/experiments/h1_criteria.py
"""
import glob
import os
import pathlib
import sys

import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, wilcoxon

ROOT = pathlib.Path(__file__).resolve().parents[2]
RESULTS = os.environ.get("RESULTS_DIR", str(ROOT / "results" / "h1_confirm"))
BASELINE = os.environ.get("BASELINE_DIR", str(ROOT / "results" / "width_term"))
ORDER = ["LifeStyle_noleak", "Concrete", "Wine_white", "Wine_red", "Abalone", "California_5k", "Adult"]


def holm(p):
    p = np.asarray(p, dtype=float); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0.0
    for r, i in enumerate(o):
        run = max(run, (m - r) * p[i]); adj[i] = min(1.0, run)
    return adj


def load(d):
    D = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(d, "res_*.csv")))], ignore_index=True)
    n_err = int(D["error"].notna().sum()) if "error" in D else 0
    if n_err:
        D = D[D["error"].isna()]
    return D, n_err


def cells(D, cols=("rmse_imp_reg", "rmse_imp_scalar", "rmse_imp_neutro")):
    C = D.groupby(["dataset", "regressor", "missing_percent"])[list(cols)].mean()
    C["gain"] = 100 * (C.rmse_imp_reg - C.rmse_imp_neutro) / C.rmse_imp_reg
    return C


def main():
    D, n_err = load(RESULTS)
    order = [n for n in ORDER if n in D.dataset.unique()]
    C = cells(D)
    out = []
    p = out.append
    p(f"Campagne : {RESULTS}")
    p(f"runs valides : {len(D)}  erreurs : {n_err}  datasets : {len(order)}  seeds : {sorted(int(s) for s in D.seed.unique())}")
    if "shrink_rho" in D:
        p("rho moyen par dataset : " + str(D.groupby("dataset").shrink_rho.mean().round(2).to_dict())
          + f"  part rho=0 : {(D.shrink_rho == 0).mean():.3f}")
    p("")

    g = C.gain
    a_ok = g.median() > 0
    p(f"(a) gain RMSE médian global : {g.median():+.3f} %  (moyen {g.mean():+.3f} %, cellules gagnantes {(g > 0).mean():.3f})"
      f"  -> {'OUI' if a_ok else 'NON'}")

    rows = []
    for n in order:
        c = C.loc[n]
        rows.append(dict(dataset=n, gain_med=c.gain.median(), win=(c.gain > 0).mean(),
                         p=wilcoxon(c.rmse_imp_neutro, c.rmse_imp_reg).pvalue))
    T = pd.DataFrame(rows).set_index("dataset"); T["p_holm"] = holm(T.p)
    n_pos = int((T.gain_med > 0).sum()); N = len(T)
    b_ok = n_pos >= 5
    p(f"(b) datasets avec gain médian > 0 : {n_pos}/{N}  -> pré-déclaré (>= 5/7) : {'OUI' if b_ok else 'NON'}"
      f" ; strict 7/7 : {'OUI' if n_pos == N == 7 else 'NON'}")
    degr = T[(T.p_holm < 0.05) & (T.gain_med < 0)]
    c_ok = degr.empty
    p(f"(c) dégradation significative (Holm < 0.05, gain < 0) : {', '.join(degr.index) if not c_ok else 'aucune'}"
      f"  -> {'OUI' if c_ok else 'NON'}")
    p("    par dataset (Wilcoxon bilatéral sur 56 cellules, Holm sur 7) :")
    for n, r in T.iterrows():
        p(f"      {n:<17} gain méd {r.gain_med:+7.3f} %  win {r.win:.2f}  p {r.p:.2e}  p_Holm {r.p_holm:.2e}")

    M = D.groupby("dataset")[["rmse_imp_reg", "rmse_imp_scalar", "rmse_imp_neutro"]].mean().loc[order]
    pw = wilcoxon(M.rmse_imp_neutro, M.rmse_imp_reg, alternative="less").pvalue
    fr = friedmanchisquare(M.rmse_imp_reg, M.rmse_imp_scalar, M.rmse_imp_neutro)
    R = M.rank(axis=1).mean()
    cd = 2.343 * np.sqrt(3 * 4 / (6 * N))
    d_ok = pw < 0.05 and fr.pvalue < 0.05
    p(f"(d) Wilcoxon unilatéral neutro < regression sur {N} moyennes : p = {pw:.4f}"
      f" ({int((M.rmse_imp_neutro < M.rmse_imp_reg).sum())}/{N} datasets plus bas)")
    p(f"    Friedman reg/scalaire/neutro : chi2 = {fr.statistic:.2f}, p = {fr.pvalue:.4f} ;"
      f" rangs moyens reg {R.rmse_imp_reg:.2f} / scalaire {R.rmse_imp_scalar:.2f} / neutro {R.rmse_imp_neutro:.2f}, CD = {cd:.2f}"
      f"  -> {'OUI' if d_ok else 'NON'}")
    p("")
    verdict = "SOUTENUE" if (a_ok and b_ok and c_ok and d_ok) else ("PARTIELLEMENT SOUTENUE" if (a_ok and c_ok) else "NON SOUTENUE")
    p(f"H1 (critères pré-déclarés) : {verdict}")

    if os.path.isdir(BASELINE) and glob.glob(os.path.join(BASELINE, "res_*.csv")):
        B, _ = load(BASELINE)
        CB = cells(B)
        j = C.join(CB[["rmse_imp_neutro"]], rsuffix="_base", how="inner")
        dv = 100 * (j.rmse_imp_neutro_base - j.rmse_imp_neutro) / j.rmse_imp_neutro_base
        p("")
        p(f"Référence {BASELINE} (joint v2.3) : gain médian global regression -> neutro = {CB.gain.median():+.3f} %")
        p("neutro decoupled_cv vs joint, gain médian % par dataset : "
          + str(dv.groupby(level=0).median().round(3).to_dict()))

    txt = "\n".join(out)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    print(txt)
    pathlib.Path(RESULTS, "h1_criteria.txt").write_text(txt + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
