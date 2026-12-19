"""
diagnostics.py — heterogeneity diagnostics computed on V before any calibration (directive D17).
"""
import numpy as np
from scipy.stats import spearmanr


def heterogeneity_diagnostics(x_hat_val, x_val, groups_val, K):
    """
    D_het   = Spearman(|x - x_hat|, |x_hat|) ;
    D_bias  = |1 - b|, b = OLS slope of x on x_hat (regression to the mean);
    D_ratio = median |e| of the top group / median |e| of the bottom group.
    """
    e = np.abs(x_val - x_hat_val)
    d_het = float(spearmanr(e, np.abs(x_hat_val)).statistic)
    xc = x_hat_val - x_hat_val.mean()
    b = float(np.sum(xc * (x_val - x_val.mean())) / (np.sum(xc ** 2) + 1e-12))
    top, bot = e[groups_val == K - 1], e[groups_val == 0]
    d_ratio = float(np.median(top) / (np.median(bot) + 1e-12)) if len(top) and len(bot) else np.nan
    return dict(D_het=d_het, D_bias=abs(1.0 - b), D_ratio=d_ratio)
