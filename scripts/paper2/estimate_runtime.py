"""
Estimation de la durée d'une campagne à partir des temps mesurés de la campagne confirmatoire v2.6
(results/h1_confirm/all_runs.csv, colonne time_s, 1 960 runs, 7 datasets).

Modèle : log t = a_regresseur + b log n + c log p, ajusté sur les 7 datasets v2.6, où n = lignes et
p = features. Une feature masquée de plus ajoute un GA complet : coût x (1 + 0,9 (k - 1)) pour k
colonnes masquées. P8 (run GA redondant supprimé) : x 0,8 sur la partie GA, appliqué globalement x 0,85.

« Temps séquentiel » = somme des durées des runs, même unité que les 6 h 33 de v2.6.
« Durée murale » = temps séquentiel / (coeurs x 0,85), les runs étant indépendants.

    python scripts/paper2/estimate_runtime.py                  # scénarios du plan
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
V26 = {"LifeStyle_noleak": (20000, 51), "Concrete": (1030, 8), "Wine_white": (4898, 11), "Wine_red": (1599, 11),
       "Abalone": (4177, 10), "California_5k": (5000, 8), "Adult": (32561, 13)}
# tailles attendues après préparation / sous-échantillonnage (corrigées par les CSV s'ils existent)
SIZES = {"Parkinsons": (5875, 18), "NHANES": (5500, 18), "BodyPerformance": (5000, 9), "Lahman": (5000, 15),
         "Communities": (1994, 121), "Ames": (2930, 44), "CNNpred_SP": (1983, 61), "FRED_MD": (790, 110),
         "Diabetes": (442, 8)}


def fit_model():
    d = pd.read_csv(REPO / "results" / "h1_confirm" / "all_runs.csv")
    d = d[d.dataset.isin(V26)]
    d["ln"] = np.log([V26[x][0] for x in d.dataset])
    d["lp"] = np.log([V26[x][1] for x in d.dataset])
    regs = sorted(d.regressor.unique())
    X = np.c_[pd.get_dummies(d.regressor)[regs].to_numpy(float), d.ln, d.lp]
    beta, *_ = np.linalg.lstsq(X, np.log(d.time_s.to_numpy()), rcond=None)
    return dict(zip(regs, beta[:-2])), beta[-2], beta[-1], d.time_s.sum() / 3600


def run_time(model, reg, name, k):
    a, b, c, _ = model
    n, p = SIZES[name]
    return float(np.exp(a[reg] + b * np.log(n) + c * np.log(p))) * (1 + 0.9 * (k - 1)) * 0.85


def baseline_time(model, name, k):
    # missForest ~ 10 fits de RandomForest, plus MICE, KNN, CQR : environ 12 runs RandomForest « RNIS »
    return 12 * run_time(model, "RandomForest", name, 1) * k / 3


def estimate(tasks, masked, nj, model=None, quiet=False):
    model = model or fit_model()
    k = 1 if masked == "fmax" else 2
    tot = sum(run_time(model, t[4], t[1], k) if t[0] == "rnis" else baseline_time(model, t[1], k) for t in tasks)
    wall = tot / (nj * 0.85)
    if not quiet:
        print(f"temps séquentiel ~ {tot / 3600:.1f} h ; durée murale sur {nj} coeurs ~ {wall / 3600:.1f} h")
    return tot / 3600, wall / 3600


if __name__ == "__main__":
    for name in SIZES:
        f = REPO / "data" / "paper2" / f"{name}.csv"
        if f.exists():
            n = len(pd.read_csv(f, usecols=[0]))
            SIZES[name] = (min(n, 5000) if name in ("Lahman", "BodyPerformance") else n, SIZES[name][1])
    model = fit_model()
    print(f"Contrôle : la campagne v2.6 totalisait {model[3]:.2f} h de temps séquentiel (somme de time_s).")
    regs = list(model[0])
    ds8 = ["Parkinsons", "NHANES", "BodyPerformance", "Lahman", "Communities", "Ames", "CNNpred_SP", "FRED_MD"]
    R7, M3 = [10, 20, 30, 40, 50, 60, 70], ["MCAR", "MAR", "MNAR"]

    def tasks(ds, mechs, rates, seeds, regs_, base=True):
        t = [("rnis", d, m, r, g, s) for d in ds for m in mechs for r in rates for s in seeds for g in regs_]
        if base:
            t += [("baseline", d, m, r, None, s) for d in ds for m in mechs for r in rates for s in seeds]
        return t

    rows = [
        ("Pilote : 8 datasets, 3 mécanismes, taux 30 et 70, 2 seeds, 14 régresseurs, 2 features",
         tasks(ds8, M3, [30, 70], range(2), regs), "both"),
        ("Confirmatoire principal : 8 datasets x 3 mécanismes x 7 taux x 5 seeds x 14 régresseurs, 2 features",
         tasks(ds8, M3, R7, range(5), regs), "both"),
        ("Variante f_max seule (comparaison 1 vs 2 features), mêmes axes, sans baselines",
         tasks(ds8, M3, R7, range(5), regs, base=False), "fmax"),
        ("Ablations (GA-FS off, joint, scalaire rétréci, K=1/3/8, folds 3/10, grille fine) : 9 variantes, MCAR, 4 taux, 5 seeds, 5 régresseurs",
         [t for _ in range(9) for t in tasks(ds8, ["MCAR"], [10, 30, 50, 70], range(5),
                                              ["Ridge", "KNN", "RandomForest", "LightGBM", "SVR"], base=False)], "fmax"),
    ]
    tot = [0, 0]
    for label, t, m in rows:
        s, w = estimate(t, m, 8, model, quiet=True)
        tot[0] += s; tot[1] += w
        print(f"- {label}\n    {len(t)} tâches : {s:.0f} h séquentielles ; ~{w:.0f} h sur 8 coeurs ({w / 24:.1f} j)")
    print(f"TOTAL : {tot[0]:.0f} h séquentielles ; ~{tot[1]:.0f} h sur 8 coeurs ({tot[1] / 24:.1f} j)")
    print("\nCoût moyen estimé d'un run (s, 1 feature) par dataset :")
    for d in ds8:
        print(f"  {d:16s} {np.mean([run_time(model, g, d, 1) for g in regs]):6.1f}")
