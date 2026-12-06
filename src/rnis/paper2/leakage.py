"""
leakage.py
==========
Choix de f_max et contrôle des fuites, appliqués à chaque dataset AVANT la campagne
(règle du papier v2.6, étendue) :

  f_max  = argmax_j |rho(X_j, y)| parmi les features non suspectes (Pearson, lignes complètes par paire)
  f_max2 = feature suivante, à condition que |rho(f_max2, f_max)| <= 0,94

Signalements
  - target_leak : |rho(X_j, y)| >= 0,99 (copie ou transformation quasi directe de la cible) ;
  - exact_combo : y est une combinaison linéaire quasi exacte des features (R^2 >= 0,9999),
                  ex. cnt = casual + registered ; les plus gros contributeurs sont listés ;
  - fmax_dup    : |rho(X_j, f_max)| > 0,94 (doublon de f_max qui rendrait l'imputation triviale) ;
  - fmax_combo  : la candidate est une combinaison linéaire quasi exacte des autres features
                  (R^2 >= 0,999), ex. Gr_Liv_Area = 1st_Flr_SF + 2nd_Flr_SF + Low_Qual_Fin_SF dans Ames :
                  MICE la retrouve exactement. La candidate est écartée et ses composantes listées ;
                  pour la garder, mettre ces composantes dans drop_columns.

Ces choix sont des décisions de conception figées avant la campagne et documentées dans la fiche.
"""

import numpy as np
import pandas as pd


def _combo_r2(X, col, k=4):
    """R^2 de col expliquée linéairement par les autres features (lignes complètes) + k plus gros contributeurs."""
    others = [c for c in X.columns if c != col]
    cc = X[others + [col]].dropna()
    if len(cc) <= len(others) + 10:
        return 0.0, []
    A = np.c_[np.ones(len(cc)), cc[others].to_numpy(float)]
    y = cc[col].to_numpy(float)
    b, *_ = np.linalg.lstsq(A, y, rcond=None)
    r2 = 1 - np.sum((y - A @ b) ** 2) / (np.sum((y - y.mean()) ** 2) + 1e-300)
    contrib = pd.Series(np.abs(b[1:]) * cc[others].std().to_numpy(), index=others).nlargest(k)
    return float(r2), list(contrib.index)


def abs_corr(df, col):
    return df.drop(columns=[col]).corrwith(df[col]).abs()


def check(df, spec, top=10, min_unique=15):
    feats = spec.feature_columns(df)
    num = df[feats + [spec.target]].apply(pd.to_numeric, errors="coerce")
    r_y = num[feats].corrwith(num[spec.target]).abs().sort_values(ascending=False)
    flags = {}
    for c, v in r_y.items():
        if v >= 0.99:
            flags.setdefault(c, []).append(f"target_leak |r|={v:.3f}")

    cc = num.dropna()
    if len(cc) > len(feats) + 10:
        X = np.c_[np.ones(len(cc)), cc[feats].to_numpy(float)]
        y = cc[spec.target].to_numpy(float)
        beta, *_ = np.linalg.lstsq(X, y, rcond=None)
        r2 = 1 - np.sum((y - X @ beta) ** 2) / np.sum((y - y.mean()) ** 2)
        if r2 >= 0.9999:
            contrib = pd.Series(np.abs(beta[1:]) * cc[feats].std().to_numpy(), index=feats).nlargest(5)
            for c in contrib.index:
                flags.setdefault(c, []).append(f"exact_combo R2={r2:.5f}")
    else:
        r2 = np.nan

    # f_max continue : les ordinales (ex. Overall_Qual 1-10) restent des features, comme dans v2.6
    cand = [c for c in r_y.index if c not in flags and num[c].nunique() >= min_unique]
    combos = {}
    for c in list(cand[:6]):
        r2c, comp = _combo_r2(num[feats], c)
        if r2c >= 0.999:
            combos[c] = comp
            flags.setdefault(c, []).append(f"fmax_combo R2={r2c:.5f} avec {comp}")
    cand = [c for c in cand if c not in combos]
    fmax = cand[0] if cand else None
    fmax2, dup = None, []
    if fmax:
        r_f = num[feats].corrwith(num[fmax]).abs()
        dup = [c for c in feats if c != fmax and r_f[c] > 0.94]
        for c in dup:
            flags.setdefault(c, []).append(f"fmax_dup |r|={r_f[c]:.3f}")
        rest = [c for c in cand[1:] if c not in dup]
        fmax2 = rest[0] if rest else None
    full = [c for c in feats if num[c].notna().all() and c not in (fmax, fmax2) and c not in flags]
    driver = None
    if fmax and full:
        driver = num[full].corrwith(num[fmax]).abs().idxmax()
    na = num[feats].isna().mean()
    return dict(
        dataset=spec.name, n=len(df), p=len(feats), r2_all=float(r2) if r2 == r2 else None,
        fmax=fmax, fmax_r=float(r_y.get(fmax, np.nan)) if fmax else None,
        fmax2=fmax2, fmax2_r=float(r_y.get(fmax2, np.nan)) if fmax2 else None,
        mar_driver=driver, flags=flags,
        top=[(c, round(float(v), 4)) for c, v in r_y.head(top).items()],
        native_na={c: round(float(v), 4) for c, v in na[na > 0].sort_values(ascending=False).items()},
        fmax_native_na=float(na.get(fmax, 0.0)) if fmax else None,
    )
