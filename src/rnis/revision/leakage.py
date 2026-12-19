"""
leakage.py — vérification automatique de fuite (directive D5).

Deux règles, appliquées avant la séparation train/test, sur les variables numériques :
  R1. Supprimer toute variable j != f_max avec |r(j, f_max)| > 0,98 ou |r(j, cible)| > 0,98.
  R2. Supprimer toute variable j pour laquelle une régression linéaire de la cible (ou de f_max)
      sur {j, k} (k une autre variable) donne R² > 0,999.

Le R² d'une régression MCO à deux variables se calcule en forme close à partir des corrélations :
    R²(y | j, k) = (r_yj² + r_yk² - 2 r_yj r_yk r_jk) / (1 - r_jk²),
ce qui évite p² ajustements. Quand |r_jk| ≈ 1, R² = max(r_yj², r_yk²).

R2 désigne une paire. Pour ne supprimer qu'un membre de la paire, la procédure est gloutonne :
à chaque itération on supprime la variable présente dans le plus de paires signalées ; à égalité,
celle dont |r| avec la variable expliquée (cible ou f_max) est le plus grand (c'est elle qui porte
la fuite). On recalcule ensuite jusqu'à ce qu'aucune paire ne dépasse le seuil.

Extension proposée (extended=True, à faire valider par l'encadrant avant de l'inscrire au
pré-enregistrement). Les règles R1-R2 sont linéaires et ne voient pas deux fuites déjà connues :
  - Life_Style : expected_burn = 2 x Session_Duration x Burns Calories (per 30 min), un produit ;
  - Adult : education est un codage bijectif (non ordonné) de education.num.
D'où deux règles supplémentaires :
  R2-log. R2 appliquée aux log des variables strictement positives (détecte produits et ratios).
  R3. Dépendance fonctionnelle : une variable discrète (<= 50 modalités) qui détermine exactement
      f_max ou la cible (écart-type intra-modalité nul et autant de modalités que de valeurs).
"""
import numpy as np
import pandas as pd

R_MAX = 0.98
R2_MAX = 0.999


def _pair_r2(r_y, R):
    """Matrice p x p des R²(y | j, k) en forme close. Diagonale = r_yj²."""
    num = r_y[:, None] ** 2 + r_y[None, :] ** 2 - 2.0 * r_y[:, None] * r_y[None, :] * R
    den = 1.0 - R ** 2
    single = np.maximum(r_y[:, None] ** 2, r_y[None, :] ** 2)
    with np.errstate(divide="ignore", invalid="ignore"):
        r2 = np.where(den > 1e-10, num / den, single)
    np.fill_diagonal(r2, r_y ** 2)
    return np.clip(r2, 0.0, 1.0)


def _greedy_pairs(num, keep, target, fmax, r2_max, rule, dataset, log):
    """Suppression gloutonne des variables signalées par R2 (sur num, déjà transformé si besoin)."""
    while len(keep) >= 2:
        C = num[keep + [target, fmax]].corr().to_numpy()
        p = len(keep)
        R = C[:p, :p]
        best = None
        for name, r_y in ((target, C[:p, p]), (fmax, C[:p, p + 1])):
            if not np.all(np.isfinite(r_y)):
                continue
            r2 = _pair_r2(r_y, R)
            np.fill_diagonal(r2, 0.0)
            flag = r2 > r2_max
            if not flag.any():
                continue
            score = flag.sum(axis=1) + 1e-3 * np.abs(r_y)          # nombre de paires, puis |r|
            j = int(np.argmax(score))
            k = int(np.argmax(np.where(flag[j], r2[j], -1)))
            cand_best = (score[j], keep[j], keep[k], name, float(r2[j, k]))
            if best is None or cand_best[0] > best[0]:
                best = cand_best
        if best is None:
            break
        _, col, partner, name, val = best
        log.append(dict(dataset=dataset, column=col, rule=rule, partner=partner, explained=name, value=val))
        keep.remove(col)
    return keep


def _functional_dependency(num, keep, target, fmax, dataset, log, max_levels=50):
    out = []
    for c in keep:
        x = num[c]
        nu = x.nunique()
        hit = None
        if 2 <= nu <= max_levels:
            for name in (fmax, target):
                g = num.groupby(x)[name]
                if (g.nunique() == 1).all() and num[name].nunique() == nu:
                    hit = name
                    break
        if hit:
            log.append(dict(dataset=dataset, column=c, rule="R3", partner="", explained=hit, value=1.0))
        else:
            out.append(c)
    return out


def leakage_check(df, target, fmax, r_max=R_MAX, r2_max=R2_MAX, dataset=None, extended=False):
    """
    Renvoie (colonnes gardées, journal). Le journal est une liste de dicts :
    dataset, column, rule, partner, explained, value.
    Les colonnes non numériques ou constantes sont ignorées (elles ne sont pas supprimées ici).
    """
    num = df.select_dtypes(include=[np.number])
    cand = [c for c in num.columns if c not in (target, fmax) and num[c].std() > 0]
    log = []

    C = num[cand + [target, fmax]].corr().to_numpy()
    p = len(cand)
    r_t, r_f = C[:p, p], C[:p, p + 1]
    keep = []
    for i, c in enumerate(cand):
        if abs(r_f[i]) > r_max:
            log.append(dict(dataset=dataset, column=c, rule="R1", partner="", explained=fmax, value=float(abs(r_f[i]))))
        elif abs(r_t[i]) > r_max:
            log.append(dict(dataset=dataset, column=c, rule="R1", partner="", explained=target, value=float(abs(r_t[i]))))
        else:
            keep.append(c)

    keep = _greedy_pairs(num, keep, target, fmax, r2_max, "R2", dataset, log)
    if extended:
        pos = [c for c in keep if (num[c] > 0).all()]
        if (num[fmax] > 0).all() and len(pos) >= 2:
            t_log = target if (num[target] > 0).all() else fmax   # cible non positive : f_max seule
            lg = np.log(num[list(dict.fromkeys(pos + [target, fmax]))].clip(lower=1e-300))
            kept_pos = _greedy_pairs(lg, list(pos), t_log, fmax, r2_max, "R2-log", dataset, log)
            keep = [c for c in keep if c not in pos or c in kept_pos]
        keep = _functional_dependency(num, keep, target, fmax, dataset, log)

    dropped = {d["column"] for d in log}
    kept = [c for c in df.columns if c not in dropped]
    return kept, log
