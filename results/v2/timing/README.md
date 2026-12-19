# D16 — timing of one full trial (Life_Style, 20,000 rows, MCAR 30 %, seed 100)

Machine: 4-core container, one trial at a time (n_jobs = 1). Wall-clock seconds per full trial (all D6–D12 methods, regressor tuned by GridSearchCV, D21 metrics, downstream evaluation):

| Regressor | Ridge | KNN | RandomForest | LightGBM | SVR | MLP | Total |
|---|---|---|---|---|---|---|---|
| s / trial | 22 | 23 | 324 | 54 | 236 | 119 | 778 |

Heaviest items: RF GridSearch (205 s) and RF downstream (97 s), SVR GridSearch (172 s), MLP GridSearch (92 s), missForest (17 s, independent of the regressor, so computed only once per (dataset, rate, mechanism, seed)).

Extrapolation (upper bound, all datasets at 20,000 rows): 778 s × 4 rates × 10 seeds × 2 mechanisms ≈ 17 core-hours per dataset; about 15 h when the imputers are computed only once. For ~43 datasets: ≈ 650 core-hours, i.e. ≈ 7 days on 4 cores, ≈ 3.5 days on 8 cores, before MNAR, D15, D18 and NSGA-II. Smaller datasets reduce this total substantially; to be revised once the CTR23 list is final.
