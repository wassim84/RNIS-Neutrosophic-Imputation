# RNIS — Robust Neutrosophic Imputation System

This project implements a robust pipeline for handling missing data using a combination of classical statistical imputation and a novel Neutrosophic Genetic Algorithm (NGA) approach.

Version **v2.3**: leakage-free protocol, conformal interval baselines and a Winkler width term in the
neutrosophic GA fitness, evaluated on 7 datasets (1,960 runs).

## 📄 Paper campaign (v2.3)

| Item | Location |
|---|---|
| Campaign results (7 datasets × 14 regressors × 4 rates × 5 seeds) | `results/width_term/` |
| β sensitivity (no width term) and method figures 1–3 | `results/multi_dataset/` |
| λ pilot for the width term | `results/width_term_pilot/` |
| Reports (FR / EN / AR, progress report, GA logic PDF) | `reports/` |
| Report figures 4–7 | `results/plots/reports/` |

Settings: β = 1.0, `fitness.width_mode = "winkler"`, λ = 0.2, K = 5 (also in `configs/config_winkler.json`).
`config.json` keeps the v2 defaults (β = 0.1, no width term), so `run_all.py` without `--config` does **not**
reproduce the campaign.

Reproduce the campaign (one dataset at a time, from the project root):

```bash
# bash; PowerShell: $env:BETA="1.0"; $env:WIDTH_MODE="winkler"; $env:LAMBDA="0.2"
export BETA=1.0 WIDTH_MODE=winkler LAMBDA=0.2
for d in LifeStyle_noleak Concrete Wine_white Wine_red Abalone California_5k Adult; do
  python scripts/experiments/run_multi_dataset.py $d all 5 10,30,50,70 results/width_term/res_$d.csv
done
RESULTS_DIR=results/width_term python scripts/experiments/analyze_multi_dataset.py
```

H1 variant (decoupled centre + CV shrinkage, pre-registered in `results/h1_pilot/PREREGISTRATION_H1.md`):
same settings plus `CENTRE_MODE=decoupled_cv`, results in `results/h1_confirm/`.

```bash
export BETA=1.0 WIDTH_MODE=winkler LAMBDA=0.2 CENTRE_MODE=decoupled_cv
for d in LifeStyle_noleak Concrete Wine_white Wine_red Abalone California_5k Adult; do
  python scripts/experiments/run_multi_dataset.py $d all 5 10,30,50,70 results/h1_confirm/res_$d.csv
done
RESULTS_DIR=results/h1_confirm python scripts/experiments/h1_criteria.py
```

Regenerate the reports and figures 4–7 from those results:

```bash
PYTHONPATH=src python -m rnis.reports.build_reports_winkler
```

`src/rnis/reports/build_word_reports.py` and `generate_avancement_docx.py` are the v1 report builders;
their figures are hard-coded and outdated.

## 📄 Deuxième papier (squelette)

Plan de travail, datasets et commandes : `docs/paper2/PLAN_PAPIER2.md`. Code : `src/rnis/paper2/`,
`scripts/paper2/`, fiches `configs/paper2/datasets/`. Les données se téléchargent avec
`python scripts/paper2/download_datasets.py` (non versionnées, dans `data/paper2/`).

## 📋 Prerequisites

Ensure you have **Python 3.8+** installed.

### Required Libraries
Install dependencies via pip:

```bash
pip install pandas numpy scipy scikit-learn xgboost lightgbm catboost matplotlib seaborn python-docx mysql-connector-python
```

### Database Setup (Optional)
If you intend to use the database features:
1. Ensure a MySQL server is running.
2. Create a database (default name: `missingdata`).
3. Update the `mysql` section in `config.json` with your credentials.

---

## ⚙️ Configuration

The pipeline is controlled by `config.json`. Key sections:

- **`dataset_path`**: Path to your input CSV file (e.g., `data/adult_5_percent.csv`).
- **`missingness`**: Range of missingness levels to test (start, end, step).
- **`mysql`**: Database connection details.
- **`neutrosophic`**: Parameters for the neutrosophic transformation (T, I, F).
- **`ga`**: Genetic Algorithm settings (population, generations, etc.).

---

## 📂 Project Structure

```
RNIS-Neutrosophic-Imputation/
├── run_all.py              # Pipeline entry point (run from the project root)
├── config.json             # Main configuration
├── pyproject.toml          # Package definition (pip install -e .)
├── CHANGES.md              # Changelog
├── configs/                # Alternative / test configurations
├── data/                   # Input datasets (never modified by the pipeline)
├── src/rnis/
│   ├── paths.py            # All project paths, defined once
│   ├── clean_plots.py      # Removes generated figures
│   ├── core/               # Neutrosophic protocol (group / row-wise), GA feature selection, grid search, DB
│   ├── pipeline/           # Phase 1, Phase 2 (GA / row-wise / stat-neutro), comparison, sensitivity, statistics
│   ├── plots/              # Figure scripts and regressor ranking
│   └── reports/            # Word report builders
├── scripts/
│   ├── verify_db_insertion.py  # DB check
│   └── data_tools/             # Dataset split / formatting, result cleanup
├── results/                # Generated outputs
│   ├── phase1/             # Imputed datasets and Phase 1 metrics
│   ├── compare/            # Phase 2 GA summaries (config "outdir")
│   ├── rowwise/            # Row-wise correction of the whole f_max column (config "rowwise.outdir")
│   ├── phase2_stat_neutro/ # Phase 2 statistical-neutrosophic results
│   └── plots/              # Figures
├── reports/                # Generated .docx reports
└── tests/                  # pytest suite
```

---

## 🚀 Usage

Always run commands from the project root.

```bash
# Full pipeline: Phase 1 -> Neutrosophic GA -> Plots (old figures are removed first)
python run_all.py full --original data/dataset.csv [--keep-plots]

# Individual steps
python run_all.py phase1
python run_all.py phase2 --original data/dataset.csv
python run_all.py ga
python run_all.py rowwise [--regressors Ridge RandomForest] [--seeds 5]
python run_all.py compare
python run_all.py plots

# Remove generated figures only (CSV/JSON/datasets untouched)
python run_all.py clean [--dry-run]
```

Every command accepts `--config <file>` and `--clean-plots`.

### Row-wise correction (`rowwise`)

Corrects the **whole** f_max column, missing values and suspected erroneous observed values alike
(`src/rnis/core/neutro_rowwise.py`). The chromosome has `3K + n` genes: one (T, I, F) triplet per
quantile group plus one correction gene per row of the dataset (2015 genes for `Life_Style_Data_10_percent.csv`).
Each row gets a cross-fitted reference `x_hat_i` and its own uncertainty `sigma_i`, so corrections and
intervals follow a non-homogeneous uncertainty. Because real errors are unknown, the column is corrupted
in a controlled way (missing rate, `rowwise.noise_rate`, `rowwise.gross_rate`) and every metric is computed
on the test rows against the true values. Results go to `results/rowwise/`; the 9 figures
(`python -m rnis.plots.plot_rowwise`, run automatically after `rowwise` and by `plots`) go to `results/plots/rowwise/`.

### Running a single module

Modules live in the `rnis` package. Either install it once in editable mode:

```bash
pip install -e .
python -m rnis.plots.plot_more_comprehensive
```

or put `src` on the path for the session (PowerShell: `$env:PYTHONPATH="src"`):

```bash
PYTHONPATH=src python -m rnis.pipeline.sensitivity_analysis
```

### Tests

```bash
python -m pytest
```

---

************************ config life style************************
 
  "dataset_path": "data/Life_Style_Data_10_percent.csv",
  "target_main": "Calories_Burned",
  "feature_max_corr": "Session_Duration (hours)",
  
************************ config Adult ************************
 
  "dataset_path": "data/adult_5_percent.csv",
  "target_main": "income",
  "feature_max_corr": "education.num",
