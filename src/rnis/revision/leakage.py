"""
leakage.py — automatic leakage check (directive D5).

Two rules, applied before the train/test split, on the numeric variables:
  R1. Drop any variable j != f_max with |r(j, f_max)| > 0.98 or |r(j, target)| > 0.98.
  R2. Drop any variable j for which a linear regression of the target (or of f_max)
      on {j, k} (k another variable) gives R² > 0.999.

The R² of a two-variable OLS regression has a closed form in terms of the correlations:
    R²(y | j, k) = (r_yj² + r_yk² - 2 r_yj r_yk r_jk) / (1 - r_jk²),
which avoids p² fits. When |r_jk| ≈ 1, R² = max(r_yj², r_yk²).

R2 flags a pair. To drop only one member of the pair, the procedure is greedy:
at each iteration the variable present in the most flagged pairs is dropped; on ties,
the one with the largest |r| with the explained variable (target or f_max), since it carries
the leak. The check is then recomputed until no pair exceeds the threshold.

Proposed extension (extended=True, to be approved by the supervisor before it enters the
pre-registration). Rules R1-R2 are linear and miss two leaks that are already known:
  - Life_Style: expected_burn = 2 x Session_Duration x Burns Calories (per 30 min), a product;
  - Adult: education is a bijective (unordered) encoding of education.num.
Hence two additional rules:
  R2-log. R2 applied to the logs of strictly positive variables (detects products and ratios).
  R3. Functional dependency: a discrete variable (<= 50 levels) that exactly determines
      f_max or the target (zero within-level standard deviation and as many levels as values).
"""
import numpy as np
import pandas as pd

R_MAX = 0.98
R2_MAX = 0.999


def _pair_r2(r_y, R):
    """p x p matrix of R²(y | j, k) in closed form. Diagonal = r_yj²."""
    num = r_y[:, None] ** 2 + r_y[None, :] ** 2 - 2.0 * r_y[:, None] * r_y[None, :] * R
    den = 1.0 - R ** 2
    single = np.maximum(r_y[:, None] ** 2, r_y[None, :] ** 2)
    with np.errstate(divide="ignore", invalid="ignore"):
        r2 = np.where(den > 1e-10, num / den, single)
    np.fill_diagonal(r2, r_y ** 2)
    return np.clip(r2, 0.0, 1.0)


def _greedy_pairs(num, keep, target, fmax, r2_max, rule, dataset, log):
    """Greedy removal of the variables flagged by R2 (on num, already transformed if needed)."""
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
            score = flag.sum(axis=1) + 1e-3 * np.abs(r_y)          # number of pairs, then |r|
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
    Returns (kept columns, log). The log is a list of dicts:
    dataset, column, rule, partner, explained, value.
    Non-numeric or constant columns are ignored (they are not dropped here).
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
            t_log = target if (num[target] > 0).all() else fmax   # non-positive target: f_max only
            lg = np.log(num[list(dict.fromkeys(pos + [target, fmax]))].clip(lower=1e-300))
            kept_pos = _greedy_pairs(lg, list(pos), t_log, fmax, r2_max, "R2-log", dataset, log)
            keep = [c for c in keep if c not in pos or c in kept_pos]
        keep = _functional_dependency(num, keep, target, fmax, dataset, log)

    dropped = {d["column"] for d in log}
    kept = [c for c in df.columns if c not in dropped]
    return kept, log
