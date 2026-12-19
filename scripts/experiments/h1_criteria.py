"""
Pre-declared H1 criteria (results/h1_pilot/PREREGISTRATION_H1.md) on a run_multi_dataset campaign.

Unit of analysis: the cell (dataset, regressor, rate), averaged over the seeds.
RMSE gain (%) = 100 * (rmse_imp_reg - rmse_imp_neutro) / rmse_imp_reg.

  (a) global median gain > 0;
  (b) median gain > 0 on >= 5/7 datasets (pre-declared); 7/7 also reported;
  (c) no significant degradation: two-sided paired Wilcoxon per dataset (56 cells), Holm over 7,
      degradation if p_Holm < 0.05 and median gain < 0;
  (d) one-sided Wilcoxon (neutro < regression) on the 7 per-dataset means, + Friedman
      (regression / scalar / neutro) over the 7 datasets.

Usage: RESULTS_DIR=results/h1_confirm [BASELINE_DIR=results/width_term] python scripts/experiments/h1_criteria.py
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
    p(f"Campaign: {RESULTS}")
    p(f"valid runs: {len(D)}  errors: {n_err}  datasets: {len(order)}  seeds: {sorted(int(s) for s in D.seed.unique())}")
    if "shrink_rho" in D:
        p("mean rho per dataset: " + str(D.groupby("dataset").shrink_rho.mean().round(2).to_dict())
          + f"  share rho=0: {(D.shrink_rho == 0).mean():.3f}")
    p("")

    g = C.gain
    a_ok = g.median() > 0
    p(f"(a) global median RMSE gain: {g.median():+.3f} %  (mean {g.mean():+.3f} %, winning cells {(g > 0).mean():.3f})"
      f"  -> {'YES' if a_ok else 'NO'}")

    rows = []
    for n in order:
        c = C.loc[n]
        rows.append(dict(dataset=n, gain_med=c.gain.median(), win=(c.gain > 0).mean(),
                         p=wilcoxon(c.rmse_imp_neutro, c.rmse_imp_reg).pvalue))
    T = pd.DataFrame(rows).set_index("dataset"); T["p_holm"] = holm(T.p)
    n_pos = int((T.gain_med > 0).sum()); N = len(T)
    b_ok = n_pos >= 5
    p(f"(b) datasets with median gain > 0: {n_pos}/{N}  -> pre-declared (>= 5/7): {'YES' if b_ok else 'NO'}"
      f"; strict 7/7: {'YES' if n_pos == N == 7 else 'NO'}")
    degr = T[(T.p_holm < 0.05) & (T.gain_med < 0)]
    c_ok = degr.empty
    p(f"(c) significant degradation (Holm < 0.05, gain < 0): {', '.join(degr.index) if not c_ok else 'none'}"
      f"  -> {'YES' if c_ok else 'NO'}")
    p("    per dataset (two-sided Wilcoxon on 56 cells, Holm over 7):")
    for n, r in T.iterrows():
        p(f"      {n:<17} median gain {r.gain_med:+7.3f} %  win {r.win:.2f}  p {r.p:.2e}  p_Holm {r.p_holm:.2e}")

    M = D.groupby("dataset")[["rmse_imp_reg", "rmse_imp_scalar", "rmse_imp_neutro"]].mean().loc[order]
    pw = wilcoxon(M.rmse_imp_neutro, M.rmse_imp_reg, alternative="less").pvalue
    fr = friedmanchisquare(M.rmse_imp_reg, M.rmse_imp_scalar, M.rmse_imp_neutro)
    R = M.rank(axis=1).mean()
    cd = 2.343 * np.sqrt(3 * 4 / (6 * N))
    d_ok = pw < 0.05 and fr.pvalue < 0.05
    p(f"(d) one-sided Wilcoxon neutro < regression on {N} means: p = {pw:.4f}"
      f" ({int((M.rmse_imp_neutro < M.rmse_imp_reg).sum())}/{N} datasets lower)")
    p(f"    Friedman reg/scalar/neutro: chi2 = {fr.statistic:.2f}, p = {fr.pvalue:.4f};"
      f" mean ranks reg {R.rmse_imp_reg:.2f} / scalar {R.rmse_imp_scalar:.2f} / neutro {R.rmse_imp_neutro:.2f}, CD = {cd:.2f}"
      f"  -> {'YES' if d_ok else 'NO'}")
    p("")
    verdict = "SUPPORTED" if (a_ok and b_ok and c_ok and d_ok) else ("PARTIALLY SUPPORTED" if (a_ok and c_ok) else "NOT SUPPORTED")
    p(f"H1 (pre-declared criteria): {verdict}")

    if os.path.isdir(BASELINE) and glob.glob(os.path.join(BASELINE, "res_*.csv")):
        B, _ = load(BASELINE)
        CB = cells(B)
        j = C.join(CB[["rmse_imp_neutro"]], rsuffix="_base", how="inner")
        dv = 100 * (j.rmse_imp_neutro_base - j.rmse_imp_neutro) / j.rmse_imp_neutro_base
        p("")
        p(f"Reference {BASELINE} (joint calibration): global median gain regression -> neutro = {CB.gain.median():+.3f} %")
        p("neutro decoupled_cv vs joint, median gain % per dataset: "
          + str(dv.groupby(level=0).median().round(3).to_dict()))

    txt = "\n".join(out)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    print(txt)
    pathlib.Path(RESULTS, "h1_criteria.txt").write_text(txt + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
