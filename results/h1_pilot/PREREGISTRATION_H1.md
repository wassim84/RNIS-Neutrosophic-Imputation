# H1 pre-registration (confirmatory campaign, written BEFORE running seeds 42-46)

Date: 2026-11-14. (English translation of the original pre-registration; the original wording is in the git history.)

## What was done before
- Development pilot only on seeds 1042-1043, datasets Concrete, Wine_red, Abalone
  (files res_*_{joint,decoupled,decoupled_cv}.csv in this folder). Seeds 42-46 of v2.3 were used
  to observe the failure of H1 (`joint` variant), not to tune the new variant.

## Evaluated method (single, main variant)
`centre_mode = "decoupled_cv"` (src/rnis/core/neutro_protocol.py):
1. (T_k, F_k) calibrated by the GA on the RMSE of V alone (+ L2, eta = 0.01);
2. shrinkage rho ∈ {0, .25, .5, .75, 1} of the shift alpha*T - gamma*F, chosen by 5-fold CV
   inside V (smallest rho on ties); T and F are multiplied by rho;
3. I_k calibrated by the GA (Winkler fitness, lambda = 0.2), centre frozen.
Unchanged settings: beta = 1, alpha = gamma = 0.1, K = 5, pop = 30, gens = 50, val_frac = 0.2.

## Confirmatory protocol (unchanged from v2.3)
7 datasets, 14 regressors, rates 10/30/50/70 %, seeds 42-46 (1,960 runs). MCAR mask on f_max only.

## Decision criterion for H1 (fixed in advance)
- Main test: Friedman over the 7 datasets (mean ranks of the imputation RMSE of regression vs
  neutro vs scalar), then neutro vs regression comparison (paired Wilcoxon on the 7 per-dataset
  means, one-sided, alpha = 0.05).
- Per dataset: paired Wilcoxon on the 56 cells (regressor x rate), two-sided, Holm over 7.
- H1 is declared SUPPORTED if (a) the global median RMSE gain is > 0, (b) the median gain is > 0
  on at least 5 of the 7 datasets, (c) no dataset shows a significant degradation
  (Holm p < 0.05 with median gain < 0), and (d) the aggregate neutro vs regression test is significant.
  Otherwise: partially supported (a and c true) or not supported.
- No dataset, rate, regressor or metric will be removed afterwards. MAE and R2 reported in the appendix.
