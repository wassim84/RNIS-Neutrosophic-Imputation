OSF DOI: `TO BE COMPLETED after deposit` · Archived commit (Zenodo): `TO BE COMPLETED` · Draft version: 2026-12-19

# Pre-registration no. 2 — revision of "GA-Calibrated Neutrosophic Intervals for Regression-Based Imputation"

This document fixes, before any run of the revision campaign, the datasets, the leakage and exclusion rules, the methods, the missingness mechanisms, the seeds, the rates, the metrics, the statistical tests and the decision criteria. **Rule: no dataset, method, rate or metric listed here may be removed later. Everything that is run is reported.** The results of the current campaign (seeds 42–51, 7 datasets) are kept as they are and become the results of the "7 original datasets".

## 1. Datasets

### 1.1 The 7 original datasets

| Dataset | Target | Masked variable (f_max) | Dropped columns |
|---|---|---|---|
| Life_Style_Data | Calories_Burned | Session_Duration (hours) | cal_balance, expected_burn |
| Concrete | strength | cement | — |
| Wine (white) | quality | alcohol | — |
| Wine (red) | quality | alcohol | — |
| Abalone | Rings | Shell_weight | — |
| California Housing (5,000 rows, random_state = 42) | median house value | median_income | — |
| Adult | income | education.num | education |

Life_Style_Data: https://www.kaggle.com/datasets/jockeroika/life-style-data, Apache 2.0 licence (to be confirmed on the dataset page, together with the author and the download date). Signs of a synthetic dataset: 20,000 rows, non-integer ages (34.91 years), meal and exercise columns with no plausible link to the person (see Section 6.1 of the paper).

### 1.2 OpenML-CTR23 suite (D3)

OpenML study 353 suite (35 regression datasets), downloaded with `openml.study.get_suite(353)`.

- **Exclusion** (rules fixed before download): a dataset is excluded if (a) n < 500, (b) fewer than 3 numeric variables remain after the leakage check (Section 2), or (c) f_max has native missing values. Excluded datasets and the reason are reported in a supplementary table (`results/v2/datasets_ctr23.csv`).
- Subsampled to at most 20,000 rows (random_state = 42).
- f_max = numeric variable with the largest |Pearson r| with the target.
- Categorical variables: one-hot if at most 10 levels, dropped otherwise.

### 1.3 Six added datasets (D4)

| Dataset | Target | Masked variable | Dropped columns (before the split) |
|---|---|---|---|
| Diamonds (OpenML 42225) | price | carat | x, y, z; cut, color, clarity encoded as ordinal integers |
| Ames Housing (OpenML 42165) | SalePrice | trial 1: f_max by the rule (OverallQual); trial 2: GrLivArea | Id; any column with native missing values; TotalBsmtSF; for trial 2: 1stFlrSF, 2ndFlrSF, LowQualFinSF |
| Superconductivity (UCI 464) | critical_temp | f_max by the rule | any variant of the same property as f_max with \|r\| > 0.95 with f_max |
| Seoul Bike Sharing (UCI 560) | Rented Bike Count | f_max by the rule (Temperature) | Date (replaced by month and weekday as integers); Dew point temperature if \|r\| > 0.95 with f_max |
| Bike Sharing, hour.csv (UCI 275) | cnt | f_max by the rule (temp) | instant, dteday, casual, registered, atemp |
| Combined Cycle Power Plant (UCI 294) | PE | f_max by the rule (AT) | none (negative control) |

The multiplicative form of the interval assumes a positive masked variable: the positivity of each masked variable is checked and reported in Table 1.

## 2. Leakage rules (D5)

Applied to every dataset (original and new), before the train / test split, on the numeric variables:

- **R1.** Drop any variable j ≠ f_max with $|r(j, f_{max})| > 0.98$ or $|r(j, y)| > 0.98$.
- **R2.** Drop any variable j for which a linear regression of the target, or of f_max, on $\{j, k\}$ (k another variable) gives $R^2 > 0.999$. The two-variable $R^2$ is computed in closed form from the correlations; when a pair is flagged, the member present in the most flagged pairs is dropped (on ties, the one with the largest |r| with the explained variable), then everything is recomputed.

Every dropped column is logged in `results/v2/leakage_log.csv` and reported in Table 1.

**Proposed amendment, to be validated with the supervisor before the deposit.** On the 7 original datasets, R1–R2 only recover cal_balance. They miss expected_burn (Life_Style: expected_burn = 2 × Session_Duration × Burns Calories (per 30 min), a product) and education (Adult: unordered bijective coding of education.num). Two added rules recover exactly the drops already made on the 7 datasets:

- **R2-log.** R2 applied to the logarithms of the strictly positive variables (products and ratios).
- **R3.** Functional dependency: a discrete variable (at most 50 levels) that exactly determines f_max or the target.

## 3. Trial protocol

Train / test split 75 / 25 (random_state = seed) before any other operation; f_max masked in train and test separately; V = 20 % of the observed training rows. All methods are fitted on the observed training rows outside V, calibrated on V where relevant, and evaluated only on the masked test rows. The target is never an input. A single seed drives everything within a trial.

## 4. Methods

### 4.1 Point imputation

1. Mean (naive reference).
2. KNNImputer(n_neighbors = 5, weights = 'distance') on standardised variables (D8).
3. MICE: IterativeImputer(BayesianRidge(), sample_posterior = True, max_iter = 10, random_state = seed × 100 + j), m = 20; point = mean of the 20 draws (D6).
4. missForest: IterativeImputer(RandomForestRegressor(n_estimators = 100), max_iter = 10, initial_strategy = 'mean') (D7).
5. Regression (tuned regressor, variables selected by GA-FS).
6. Scalar calibration with shrinkage: $\hat{x}\,(1 + \rho^{*}(c_k - 1))$, $c_k$ from Eq. (8), $\rho \in \{0,\,0.25,\,0.5,\,0.75,\,1\}$ chosen by the same 5-fold cross-validation inside V as the neutrosophic centre (D11).
7. Neutrosophic centre (steps 1–2 of the method, with CV shrinkage).
8. Closed-form centre: $s_k = \sum \hat{x}(x - \hat{x}) / (\sum \hat{x}^2 + \lambda')$, bounded to $[-0.1,\,0.1]$, with $\lambda' = 2\,n\,\mathrm{sd}(x_V)\,\mathrm{RMSE}_0\,\eta / (K\alpha^2)$ (penalty equivalent to the η term, linearised at $s = 0$) (D12).

### 4.2 Intervals

1. Neutrosophic interval (step 3, GA, Winkler score).
2. Split-conformal (finite-sample quantile $\lceil (n_V+1)(1-a) \rceil / n_V$).
3. Group-conformal (same finite-sample quantile, per group, relative error).
4. **EQ-group** (D10): $h_k$ = empirical 0.90 quantile (method = 'higher') of $|x_V - \hat{x}_V| / |\hat{x}_V|$ in group k, without finite-sample correction; interval $\hat{x} \pm h_k|\hat{x}|$.
5. **Weighted EQ-group** (proposed addition): same quantile weighted by $|\hat{x}_V|$. It is the exact minimiser of the Winkler score of $\hat{x} \pm h|\hat{x}|$; the two coincide when $|\hat{x}|$ varies little within the group.
6. CQR: LGBMRegressor quantiles 0.05 and 0.95 on fit, conformal correction on V, a = 0.10 (D9).
7. MICE-PI: 5th and 95th percentiles of the 20 MICE draws (D6).
8. Step 3 by L-BFGS-B (bounds [0, 1], initialisation $I_k = 0.5$), same Winkler objective (D12).
9. NSGA-II on the partition (D19): pymoo NSGA2(pop_size = 40), 100 generations; variables K ∈ {2, …, 8}, K − 1 sorted quantile levels, K values $I_k$; objectives MPIW / SD(x_V) and |PICP − 0.90| in 5-fold CV inside V.

### 4.3 Regressors (D13)

Ridge, KNN, RandomForest, LightGBM, SVR, MLP, tuned by GridSearchCV(cv = 5, scoring = 'neg_root_mean_squared_error') on the fit rows only, with the grids of directive D13. The 14-regressor results of the current campaign move to the supplementary material.

## 5. Mechanisms, seeds, rates (D14–D16)

- MCAR; MAR: $p_i = \sigma(a + 2 z_i)$, z = standardised observed variable most correlated with f_max (excluding the target), a found by bisection so that mean($p_i$) = r; MNAR (self-masking): same formula with z = standardised f_max, presented as a stress test.
- Confirmatory seeds: 100–109 (10 seeds). Rates: 10, 30, 50, 70 %.
- Main campaign: all included datasets × 6 regressors × 4 rates × 10 seeds × {MCAR, MAR}. MNAR: 7 original datasets + the 6 datasets of D4. If the estimated time exceeds two weeks of compute, CTR23 drops to 5 seeds (never fewer datasets).
- Multi-variable masking (D15): Diamonds, Ames, California, Concrete, Wine (white); the 3 variables with the largest |r| with the target, each MCAR at rate r, imputed one at a time by decreasing |r| (mean for the other masked variables); each variable reported separately.
- Ablations (D18): 7 original datasets, seeds 100–104, MCAR, six regressors: GA-FS on / off; K ∈ {1, 3, 5, 8}; grouping score x̂ vs |residual| predicted out-of-fold by RandomForest; removal of the intermediate GA run of step 3.
- NSGA-II (D19): 7 original datasets + 6 from D4, LightGBM and Ridge, seeds 100–104, MCAR 30 %.

## 6. Metrics (D21) and diagnostics (D17)

- Point: RMSE, MAE, NRMSE = RMSE / SD(true masked values), R², $\Delta = 100\,(\mathrm{RMSE}_{reg} - \mathrm{RMSE}_{method}) / \mathrm{RMSE}_{reg}$.
- Bias by region: mean signed error per decile of the true value.
- Distribution: Var(imputed) / Var(true), Wasserstein-1, mean |Δ corr| between f_max and the other variables.
- Interval: PICP, per-group PICP (minimum = worst group), MPIW, NMPIW = MPIW / range(x_test), Winkler score (a = 0.10).
- Downstream: test RMSE of the target model; for Ridge, relative bias of the f_max coefficient with respect to the complete-data model.
- Method: ρ*, $s_k$, $I_k$, $D_{het}$, $D_{bias}$, $D_{ratio}$, best GA fitness per generation.
- Cost: wall-clock seconds per method and per trial.
- Diagnostics on V before calibration: $D_{het}$ = Spearman(|e|, |x̂|); $D_{bias}$ = |1 − b|, b the OLS slope of $x_V$ on $\hat{x}_V$; $D_{ratio}$ = median |e| of the top group / of the bottom group.

## 7. Statistical tests (D22)

- Unit of analysis: cell (dataset, regressor, rate, mechanism) averaged over seeds.
- Per dataset: two-sided paired Wilcoxon vs regression, Holm correction across datasets.
- Across datasets: Friedman + Nemenyi critical-difference diagram (autorank), one block per dataset, separately for NRMSE and for the Winkler score.
- Effect sizes: median Δ with 95 % bootstrap CI (10,000 resamples of the cells); wins / ties / losses, tie = |Δ| < 0.1 %.

## 8. Decision criteria

**H1 (D23)** is confirmed if the median Δ over all cells is > 0, its 95 % bootstrap CI excludes 0, and the neutrosophic centre ranks better than scalar calibration with shrinkage in the CD diagram.

**H3 (D23)** is confirmed if the neutrosophic interval has a lower median Winkler score than EQ-group, CQR and group-conformal, with a worst-group PICP ≥ 0.85.

**Role of the GA (D20).**
- If the median of WIS_GA / WIS_EQ-group over all cells is in [0.99, 1.01], step 3 is replaced by EQ-group and the GA is only presented for the NSGA-II partition search.
- If the median of $|s_k(\mathrm{GA}) - s_k(\text{closed form})| < 0.005$, step 1 is replaced by the closed form.
- If NSGA-II does not dominate the conformal points on at least half of the datasets, "GA" is removed from the title.

**Conditional analysis (D24).** Spearman correlation between Δ and each of $D_{het}$, $D_{bias}$, $D_{ratio}$; median split on the best diagnostic, median Δ (CI) in each half. The threshold is set on the 7 original datasets and evaluated only on CTR23 + D4.
