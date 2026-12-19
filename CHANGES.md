# RNIS (Robust Neutrosophic Imputation System) - Change Log (CHANGES.md)

This document summarises the methodological-integrity fixes, the removal of data leakage and the vectorised refactoring applied to the RNIS project, following the senior ML specification.

---

## 1. Fixes to Critical Issues (F1 to F9)

| Ref. | Modified File | Modified Function / Block | Original Problem | Fix |
| :--- | :--- | :--- | :--- | :--- |
| **F1** | `neutro_protocol.py`<br>`phase2_neutrosophic_ga.py` | `fitness`, `neutro_bounds`<br>`run_neutrosophic_ga` | The GA fitness scored the prediction of the downstream target $y$ instead of the imputation of $f_{\max}$, with one triplet per row. The GA "cheated" by adjusting the input to recover the label. | The fitness now calibrates the interval and centre of the feature $f_{\max}$ against its known true value on the internal validation split (with no information on the target $y$). A chromosome assigns exactly **one $(T,I,F)$ triplet per KMeans cluster** ($K=5$). |
| **F2** | `neutro_protocol.py` | `run_level` (steps a, d, h) | The base model was trained on all rows and then evaluated on the same rows (*in-sample* error). | Strict prior split with `train_test_split(test_size=0.25, random_state=seed)` **before** any other operation. Training is restricted to the train set; evaluation is strictly *out-of-sample* on the held-out test set. |
| **F3** | `neutro_protocol.py` | `run_level` (steps f, g, h) | Methodological asymmetry: the baseline was computed with `cross_val_predict` while the neutrosophic correction was evaluated *in-sample*. | The baseline regression, the scalar calibration and the neutrosophic correction are evaluated identically and symmetrically on the *held-out test missing rows*. |
| **F4** | `neutro_protocol.py` | `run_level` (step f) | `sample_idx` was drawn from all rows of the dataset, without distinguishing observed rows from missing rows. | The neutrosophic correction and the imputation are applied **only** to the missing rows of the test set (`test_missing_idx`). Observed test rows stay bit-for-bit unchanged. |
| **F5** | `neutro_protocol.py` | `run_level` (step g) | `df_original` was never used during evaluation, which prevented any real comparison between imputed values and the ground truth. | The held-out true value of $f_{\max}$ in the test set is the reference for the actual imputation metrics (`rmse_imp_reg`, `rmse_imp_scalar`, `rmse_imp_neutro`, `mae`, `r2`, `picp_neutro`, `mpiw_neutro`). |
| **F6** | `neutro_protocol.py` | `run_level` (step d) | Feature selection and scaling were fitted on the full dataset (observed + missing + test $X$ and $y$). | `StandardScaler`, feature selection (`ga_feature_selection`) and the imputation regressor are fitted **only on the observed rows of the training split** (`train_fit_idx`), formally excluding $f_{\max}$ AND the downstream target. |
| **F7** | `phase1_imputation.py` | `main` | The best Phase 1 imputer was selected by minimising the RMSE on the masked test values (test leakage). Moreover, evaluating statistical imputers on unmasked validation data left the values untouched. | The best imputer is now selected on an internal validation split (20 % of the observed rows, `val_rmse`), with proper simulated imputation via `imp_val.statistics_[0]` for statistical imputers and `reg.predict(X_val)` for regressions, removing any leakage. |
| **F8** | `phase2_stat_neutro.py`<br>`sensitivity_analysis.py`<br>`compare_phase1_phase2.py` | `compute_neutrosophic_bounds`<br>`sensitivity_analysis`<br>`neutrosophic_convex_anchor_impute_fmax` | Inconsistent and redundant formulas: the neutrosophic bounds were duplicated with undocumented variations, and `compare_phase1_phase2.py` used a different convex operator ($T \cdot \hat{x} + I \cdot (\hat{x} + \epsilon) + F \cdot \text{median}$). | Formulas unified by importing `neutro_bounds` from `neutro_protocol.py`. In `compare_phase1_phase2.py`, the alternative operator was explicitly renamed `NeutroConvexAnchor` to remove any ambiguity. |
| **F9** | `config.json` | root, `feature_selection`, `ga` | `dataset_path` pointed to a 1 % sample (`Life_Style_Data_1_percent.csv`) and `feature_selection.method` was `"rfe"`. | `dataset_path` set to the full dataset (`data/Life_Style_Data_numeric.csv`), `feature_selection.method` set to `"ga"`, added `"n_clusters": 5`, `"val_frac": 0.2`, `"target_coverage": 0.9`, `"n_seeds": 10`, and removed the obsolete `sample_size` and `stop_on_improvement` parameters. |

---

## 2. Completed Steps (Steps 1 to 8)

### Step 1: Central module `neutro_protocol.py`
- Vectorised hyperparameters: $\alpha = \beta = \gamma = 0.1$.
- `GRID`: the 215 triplets $(T, I, F) \in [0.0, 1.0]^3$ with step 0.2 satisfying $T + I + F > 0$.
- `neutro_bounds(x_hat, T, I, F, a, b, g)`:
  $$c = \hat{x} \cdot (1 + \alpha T - \gamma F), \quad half = \beta \cdot I \cdot |\hat{x}|, \quad [lo, hi] = [c - half, c + half]$$
- `fitness(chrom, x_hat, x_true, groups, target_cov=0.90, lam=1.0)`: RMSE normalised by the standard deviation of $x_{true}$ plus a PICP coverage penalty.
- `scalar_calibration(x_hat, x_true, groups, K, lo=0.9, hi=1.2)`: optimal per-group weighted least-squares calibration, bounded to $[0.9, 1.2]$.
- `ga_fit(fit_fn, n_genes, pop=30, gens=50, cx=0.5, mut=0.02, k=3, seed=42)`: vectorised genetic algorithm with tournament selection ($k=3$), uniform crossover, random mutation and elitism of 1.

### Step 2: Execution protocol `run_level`
Executed in strict order, without leakage:
1. `train_test_split` (75 % train / 25 % test, `random_state=seed`) before any other operation.
2. MCAR masking of $f_{\max}$ at the given rate, separately in train and test.
3. Internal validation masking: 20 % of the observed train rows (`train_obs_idx`).
4. Fitting on `train_fit_idx` only: `StandardScaler`, GA-FS selection, imputation regressor, `KMeans(n_clusters=5)`.
5. Calibration of the neutrosophic triplets and of the scalar coefficients $c_k$ on the internal validation split.
6. Parameters frozen and applied once to the missing rows of the test set.
7. Out-of-sample imputation metrics computed with the true value of $f_{\max}$.
8. Downstream evaluation on the prediction of the target `Calories_Burned` (baseline vs neutro RMSE).

### Step 3: Refactoring of `phase2_neutrosophic_ga.py`
- The body of `run_neutrosophic_ga` replaced by a direct call to `run_level`.
- Removed the old `evaluate_individual` function, the `cross_val_predict` calls, the in-sample evaluation and the per-row majority vote.
- `compute_diversity` replaced by a vectorised NumPy distance-matrix computation.
- Robust MySQL insertion kept, with all network/schema exceptions caught.

### Step 4: Multiple random seeds in `run_all_levels`
- Loop over 10 seeds ($seed + k$ for $k \in \{0, \dots, 9\}$).
- Per-run results saved to `compare_results/ga_all_levels_summary.csv`.
- Aggregated results (mean and standard deviation per rate and regressor) saved to `compare_results/ga_all_levels_summary_aggregated.csv`.

### Step 5: Formula factoring and deduplication
- Hard-coded formulas in `phase2_stat_neutro.py` and `sensitivity_analysis.py` replaced by an import of `neutro_bounds`.
- Clarified naming of the convex anchoring operator in `compare_phase1_phase2.py`.

### Step 6: Model selection fix in `phase1_imputation.py`
- The best imputation model is evaluated and selected strictly on `val_rmse`, computed on the validation subset of the observed rows.

### Step 7: `config.json` compliance
- Dataset set to `Life_Style_Data_numeric.csv`.
- `feature_selection.method = "ga"`.
- Explicit parameters: `n_clusters = 5`, `val_frac = 0.2`, `target_coverage = 0.9`, `n_seeds = 10`.

### Step 8: Plotting scripts
- `plot_comparison.py`, `plot_advanced_comparison.py`, `plot_superiority.py`, `plot_alternative_proofs.py`, `plot_3methods_per_regressor.py`, `rank_regressors.py` and `plot_phase2_improvements.py` adapted to read the aggregated multi-seed structure without recomputing metrics.

---

## 3. Unit and Integrity Test Suite (`tests/test_neutro_protocol.py`)

The 9 strict tests pass (9 passed):
1. `test_1_chromosome_length_3k`: the chromosome length is exactly $3K$ for rate = 10, 40 and 70.
2. `test_2_assign_groups_quantile_edges`: balanced partition into 5 quantiles on $s = \text{np.arange}(1000)$ (size difference $\le 1$) and correct routing of out-of-range values.
3. `test_3_neutro_bounds_exact_and_zero`: `neutro_bounds(100, 0.8, 0.5, 0.3) == (105.0, 100.0, 110.0)`, and with $T = I = F = 0$, $center = \hat{x}$ and $width = 0$.
4. `test_4_permuting_y_does_not_affect_imputation`: full isolation from the downstream target $y$: permuting it changes neither $\theta^*$ nor the neutrosophic RMSE.
5. `test_5_test_fmax_nan_before_eval`: the true $f_{\max}$ of the test rows is set to NaN before calibration: no data leakage.
6. `test_6_only_missing_test_rows_modified`: only the missing test rows are modified; observed rows stay bit-for-bit equal.
7. `test_7_deterministic_reproducibility`: full determinism and exact reproducibility with `seed=42`.
8. `test_8_placebo_synthetic`: placebo test on a homoscedastic synthetic dataset: $|\text{RMSE}_{\text{neutro}} - \text{RMSE}_{\text{reg}}| / \text{RMSE}_{\text{reg}} < 0.02$ at every rate from 10 to 70 %.
9. `test_9_grouping_score_uncertainty_linear_regression`: the uncertainty mode on a linear model explicitly raises a `ValueError`.

---

## 4. Redesign of the Neutrosophic Chromosome (Phase 2 — Continuous Per-Group Triplets)

### Rationale and Architecture
- **Problem solved**: in earlier versions the chromosome held one triplet per missing row (thousands to tens of thousands of genes depending on the rate), which required the unknown true value of each missing row during fitness evaluation (leakage by construction).
- **New formalism**:
  - The chromosome $\theta \in [0, 1]^{3K}$ holds exactly $3K$ real genes, decoded into a $K \times 3$ matrix $(T_k, I_k, F_k)_{k=0}^{K-1}$ by `decode(theta, K)`. Its length is constant and independent of the missing rate.
  - Observations are grouped into $K$ balanced quantile groups (`quantile_edges` and `assign_groups`) computed on the internal validation set $V$ from `grouping_score`.
  - `grouping_score` supports two grouping modes:
    1. `"imputed"` (default): model prediction $s_i = \hat{x}_i$ (compatible with all 14 regressors).
    2. `"uncertainty"`: standard deviation of the individual tree predictions for ensemble methods (`RandomForest`, `ExtraTrees`).
  - Vectorised fitness with regularisation:
    $$\text{fitness}(\theta) = \frac{\text{RMSE}(x_{\text{true}}, c)}{\text{std}(x_{\text{true}}) + 10^{-12}} + \lambda |\text{PICP} - \text{target\_cov}| + \eta \cdot \frac{1}{K}\sum_{k=0}^{K-1} (T_k^2 + F_k^2)$$
  - Vectorised continuous genetic algorithm `ga_fit` on $\mathbb{R}^{3K}$ with truncated Gaussian mutation, uniform crossover and elitism.
- **Out-of-sample sensitivity to $K$ (`k_sensitivity.csv`)**:
  - The internal validation split $V$ is divided into two halves $V_1$ and $V_2$.
  - The chromosome is calibrated on $V_1$ and the out-of-sample fitness is evaluated on $V_2$ for the grid $K \in \{3, 5, 8\}$.
  - The test set is never used to select or evaluate $K$.
- **Per-rate visualisation**:
  - A multi-panel plot (`shift_uncertainty_by_group.png`) shows the centre shift $\alpha T_k - \gamma F_k$ and the indeterminacy $I_k$ for each group across all missing rates (10 % to 70 %).


---

## 5. Paper v2 alignment (2026-11-04)

| File | Change |
| :--- | :--- |
| `config.json` | `drop_columns: ["cal_balance", "expected_burn"]`: `Calories_Burned = Calories - cal_balance` exactly, and `expected_burn` has r = 0.944 with $f_{\max}$ (leakage). The CSV files in `results/compare/` were produced **before** this change. |
| `neutro_protocol.py` | `drop_columns` applied in `run_level` and `run_k_sensitivity`; $f_{\max}$ cast to float (fixes the failure on `adult_numeric.csv`); $\alpha, \beta, \gamma$ read from `cfg["neutrosophic"]` (previously ignored); conformal interval baselines calibrated on V (`picp_conf`, `mpiw_conf`, `wis_conf`: absolute split; `*_confg`: relative per group); Winkler interval score `wis_neutro`. |
| `grid_search_utils.py` | LightGBM `n_jobs=1`: with `n_jobs=-1` inside joblib workers, one run went from 0.3 s to 336 s (CPU oversubscription). |
| `phase2_neutrosophic_ga.py` | New columns in the summary CSV files. |
| `scripts/experiments/run_multi_dataset.py` | Campaign of 7 datasets × 14 regressors × 4 rates × 5 seeds (`BETA` variable for the sensitivity to $\beta$). |
| `tests/test_neutro_protocol.py` | Tests 10 (conformal quantile, PICP/MPIW/Winkler) and 11 (`drop_columns`). |

---

## 6. H1 variant: decoupled centre + CV shrinkage (2026-11-15)

Port of the `decoupled_cv` variant (PR 4 of RNIS.Life_Style_Data). The default `joint` mode (v2.3) is unchanged.

| File | Change |
| :--- | :--- |
| `neutro_protocol.py` | `fitness.centre_mode` ∈ {`joint` (default), `decoupled`, `decoupled_cv`}. `decoupled`: (T, F) calibrated by the GA on the RMSE of V alone (+ L2), then I calibrated with the full (Winkler) fitness at a frozen centre. `decoupled_cv`: in addition, the shift α T − γ F is shrunk by ρ ∈ {0, .25, .5, .75, 1} chosen by 5-fold CV inside V (smallest ρ on ties), then I is re-optimised. New functions `centre_fitness`, `fit_width_given_centre`, `fit_decoupled`, `cv_shrinkage`; `run_level` returns `shrink_rho`. |
| `scripts/experiments/run_multi_dataset.py` | Variables `CENTRE_MODE` and `SEED0` (default 42); `shrink_rho` column. |
| `scripts/experiments/h1_criteria.py` | Pre-registered H1 criteria (a)–(d): median gain, number of datasets, Holm, Wilcoxon + Friedman. |
| `results/h1_pilot/` | Pre-registration and development pilot (seeds 1042-1043), taken from the PR. |
| `results/h1_confirm/` | Confirmatory campaign, seeds 42-46, re-run in this repository. |
| `tests/test_neutro_protocol.py` | Tests 12 (deterministic `decoupled_cv`, ρ in the grid, default `joint` unchanged) and 13 (unknown `centre_mode`). |

---

## 7. Revision v2 (2026-12-19)

- New module `src/rnis/revision/` (leakage audit, baselines, missingness mechanisms, diagnostics, regressors, datasets, trial) and scripts in `scripts/revision/`; see `results/v2/PREREG_v2.md`.
- All documents, code comments, docstrings and plot titles are in English only. French and Arabic report generators and outputs were removed; `RNIS_Synthesis_Report_EN.docx` is kept.
