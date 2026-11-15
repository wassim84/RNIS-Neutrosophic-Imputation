# RNIS (Robust Neutrosophic Imputation System) - Journal des Modifications (CHANGES.md)

Ce document récapitule l'ensemble des corrections d'intégrité méthodologique, d'élimination des fuites de données (*data leakage*) et de refactorisation vectorisée apportées au projet RNIS conformément au cahier des charges senior ML.

---

## 1. Corrections des Problèmes Critiques (F1 à F9)

| Réf. | Fichier Modifié | Fonction / Bloc Modifié | Description du Problème Initial | Correction Apportée |
| :--- | :--- | :--- | :--- | :--- |
| **F1** | `neutro_protocol.py`<br>`phase2_neutrosophic_ga.py` | `fitness`, `neutro_bounds`<br>`run_neutrosophic_ga` | La fitness du GA évaluait la prédiction de la cible aval $y$ au lieu de l'imputation de $f_{\max}$, avec un triplet par ligne. Le GA "trichait" en ajustant l'entrée pour retrouver l'étiquette. | La fitness calibre désormais l'intervalle et le centre de la feature $f_{\max}$ par rapport à sa vraie valeur connue sur le split de validation interne (sans aucune information sur la cible $y$). Un chromosome attribue exactement **un triplet $(T,I,F)$ par cluster KMeans** ($K=5$). |
| **F2** | `neutro_protocol.py` | `run_level` (étapes a, d, h) | Le modèle de base était entraîné sur toutes les lignes puis évalué sur ces mêmes lignes (erreur *in-sample*). | Séparation stricte préalable par `train_test_split(test_size=0.25, random_state=seed)` **avant** toute opération. L'entraînement est strictement restreint au train ; l'évaluation est strictement *out-of-sample* sur le test tenu à l'écart. |
| **F3** | `neutro_protocol.py` | `run_level` (étapes f, g, h) | Asymétrie méthodologique : la baseline était calculée par `cross_val_predict` alors que la correction neutrosophique était évaluée en *in-sample*. | La régression baseline, la calibration scalaire et la correction neutrosophique sont évaluées de manière rigoureusement identique et symétrique sur les lignes manquantes du test (*held-out test missing rows*). |
| **F4** | `neutro_protocol.py` | `run_level` (étape f) | `sample_idx` était échantillonné parmi toutes les lignes du dataset, sans distinction entre lignes observées et lignes manquantes. | La correction neutrosophique et l'imputation sont appliquées **exclusivement** aux lignes manquantes du jeu de test (`test_missing_idx`). Les lignes observées du test restent strictement inchangées bit à bit. |
| **F5** | `neutro_protocol.py` | `run_level` (étape g) | `df_original` n'était jamais exploité lors de l'évaluation, empêchant toute comparaison réelle entre les valeurs imputées et le sol de vérité (*ground truth*). | La vraie valeur de $f_{\max}$ tenue à l'écart dans le test sert de référence absolue pour calculer les métriques réelles d'imputation (`rmse_imp_reg`, `rmse_imp_scalar`, `rmse_imp_neutro`, `mae`, `r2`, `picp_neutro`, `mpiw_neutro`). |
| **F6** | `neutro_protocol.py` | `run_level` (étape d) | La sélection de features et le scaling étaient ajustés sur le dataset complet ($X$ et $y$ observés + manquants + test). | `StandardScaler`, la sélection de features (`ga_feature_selection`) et le régresseur d'imputation sont ajustés **uniquement sur les lignes observées du train d'entraînement** (`train_fit_idx`), en excluant formellement $f_{\max}$ ET la cible aval. |
| **F7** | `phase1_imputation.py` | `main` | Le meilleur imputeur de la Phase 1 était sélectionné en minimisant la RMSE sur les valeurs masquées de test (fuite d'information du test). De plus, l'évaluation des imputeurs statistiques sur validation non masquée laissait les valeurs intactes. | Le meilleur imputeur est désormais sélectionné sur un split de validation interne (20 % des lignes observées, `val_rmse`), avec imputation simulée rigoureuse via `imp_val.statistics_[0]` pour les imputeurs statistiques et `reg.predict(X_val)` pour les régressions, éliminant toute fuite d'information. |
| **F8** | `phase2_stat_neutro.py`<br>`sensitivity_analysis.py`<br>`compare_phase1_phase2.py` | `compute_neutrosophic_bounds`<br>`sensitivity_analysis`<br>`neutrosophic_convex_anchor_impute_fmax` | Formules incohérentes et redondantes : les bornes neutrosophiques étaient dupliquées avec des variations non documentées, et `compare_phase1_phase2.py` utilisait un opérateur convexe différent ($T \cdot \hat{x} + I \cdot (\hat{x} + \epsilon) + F \cdot \text{median}$). | Formules unifiées par l'importation centralisée de `neutro_bounds` depuis `neutro_protocol.py`. Dans `compare_phase1_phase2.py`, l'opérateur alternatif a été explicitement renommé `NeutroConvexAnchor` pour éliminer toute ambiguïté. |
| **F9** | `config.json` | racine, `feature_selection`, `ga` | `dataset_path` pointait vers un échantillon de 1% (`Life_Style_Data_1_percent.csv`) et `feature_selection.method` valait `"rfe"`. | `dataset_path` configuré sur le dataset complet (`data/Life_Style_Data_numeric.csv`), `feature_selection.method` fixé à `"ga"`, ajout de `"n_clusters": 5`, `"val_frac": 0.2`, `"target_coverage": 0.9`, `"n_seeds": 10`, et suppression des paramètres obsolètes `sample_size` et `stop_on_improvement`. |

---

## 2. Étapes Réalisées (Étapes 1 à 8)

### Étape 1 : Création du module central `neutro_protocol.py`
- Définition des hyperparamètres vectorisés : $\alpha = \beta = \gamma = 0.1$.
- Construction de `GRID` : ensemble des 215 triplets $(T, I, F) \in [0.0, 1.0]^3$ par pas de 0.2 vérifiant $T + I + F > 0$.
- `neutro_bounds(x_hat, T, I, F, a, b, g)` :
  $$c = \hat{x} \cdot (1 + \alpha T - \gamma F), \quad half = \beta \cdot I \cdot |\hat{x}|, \quad [lo, hi] = [c - half, c + half]$$
- `fitness(chrom, x_hat, x_true, groups, target_cov=0.90, lam=1.0)` : normalisation RMSE par l'écart-type de $x_{true}$ et pénalité de couverture PICP.
- `scalar_calibration(x_hat, x_true, groups, K, lo=0.9, hi=1.2)` : calibration optimale par moindres carrés pondérés par groupe, bornée sur $[0.9, 1.2]$.
- `ga_fit(fit_fn, n_genes, pop=30, gens=50, cx=0.5, mut=0.02, k=3, seed=42)` : algorithme génétique vectorisé avec sélection par tournoi ($k=3$), croisement uniforme, mutation aléatoire et élitisme de 1.

### Étape 2 : Implémentation du protocole d'exécution `run_level`
Exécution en ordre strict sans fuite :
1. `train_test_split` (75% train / 25% test, `random_state=seed`) avant toute opération.
2. Masquage MCAR de $f_{\max}$ au taux donné séparément dans train et test.
3. Masquage de validation interne : 20% des lignes observées du train (`train_obs_idx`).
4. Ajustement sur `train_fit_idx` uniquement : `StandardScaler`, sélection GA-FS, régresseur d'imputation, `KMeans(n_clusters=5)`.
5. Calibration des triplets neutrosophiques et des coefficients scalaires $c_k$ sur le split de validation interne.
6. Gel des paramètres et application unique sur les lignes manquantes du jeu de test.
7. Calcul des métriques d'imputation out-of-sample avec la vraie valeur de $f_{\max}$.
8. Évaluation en aval sur la prédiction de la cible `Calories_Burned` (RMSE baseline vs neutro).

### Étape 3 : Refactorisation de `phase2_neutrosophic_ga.py`
- Remplacement du corps de `run_neutrosophic_ga` par un appel direct à `run_level`.
- Suppression de l'ancienne fonction `evaluate_individual`, des appels à `cross_val_predict`, de l'évaluation in-sample et du vote majoritaire par ligne.
- Remplacement de `compute_diversity` par un calcul de distance matricielle vectorisé NumPy.
- Maintien d'une insertion MySQL robuste avec capture totale des exceptions réseau/schéma.

### Étape 4 : Gestion multi-grain des graines aléatoires dans `run_all_levels`
- Boucle itérative sur 10 seeds ($seed + k$ pour $k \in \{0, \dots, 9\}$).
- Sauvegarde détaillée par exécution dans `compare_results/ga_all_levels_summary.csv`.
- Sauvegarde agrégée (moyenne et écart-type par taux et régresseur) dans `compare_results/ga_all_levels_summary_aggregated.csv`.

### Étape 5 : Factorisation des formules et déduplication
- Remplacement des formules codées en dur dans `phase2_stat_neutro.py` et `sensitivity_analysis.py` par l'import de `neutro_bounds`.
- Clarification sémantique de l'opérateur d'ancrage convexe dans `compare_phase1_phase2.py`.

### Étape 6 : Correction de la sélection de modèle dans `phase1_imputation.py`
- Évaluation et sélection du meilleur modèle d'imputation basées strictement sur `val_rmse` calculée sur le sous-ensemble de validation des lignes observées.

### Étape 7 : Mise en conformité de `config.json`
- Dataset configuré sur `Life_Style_Data_numeric.csv`.
- `feature_selection.method = "ga"`.
- Définition explicite des paramètres : `n_clusters = 5`, `val_frac = 0.2`, `target_coverage = 0.9`, `n_seeds = 10`.

### Étape 8 : Adaptation des scripts de visualisation
- Adaptation des scripts `plot_comparison.py`, `plot_advanced_comparison.py`, `plot_superiority.py`, `plot_alternative_proofs.py`, `plot_3methods_per_regressor.py`, `rank_regressors.py` et `plot_phase2_improvements.py` pour ingérer la structure multi-seeds agrégée sans recalculer de métriques.

---

## 3. Suite de Tests Unitaires et Integrite (`tests/test_neutro_protocol.py`)

Les 9 tests stricts sont valides avec succes (9 passed) :
1. `test_1_chromosome_length_3k` : La longueur du chromosome vaut exactement $3K$ pour rate = 10, 40 et 70.
2. `test_2_assign_groups_quantile_edges` : Partitionnement equilibre en 5 quantiles sur $s = \text{np.arange}(1000)$ (difference d'effectifs $\le 1$) et routage correct des valeurs hors bornes.
3. `test_3_neutro_bounds_exact_and_zero` : `neutro_bounds(100, 0.8, 0.5, 0.3) == (105.0, 100.0, 110.0)` et avec $T = I = F = 0$, $center = \hat{x}$ et $largeur = 0$.
4. `test_4_permuting_y_does_not_affect_imputation` : Etancheite totale vis-a-vis de la cible aval $y$ : sa permutation ne modifie ni $\theta^*$ ni la RMSE neutrosophique.
5. `test_5_test_fmax_nan_before_eval` : Remplacement par NaN de la vraie $f_{\max}$ des lignes de test avant calibration : aucune fuite de donnees.
6. `test_6_only_missing_test_rows_modified` : Seules les lignes manquantes du test sont modifiees ; les lignes observees restent egales bit a bit.
7. `test_7_deterministic_reproducibility` : Determinisme complet et reproductibilite exacte avec `seed=42`.
8. `test_8_placebo_synthetic` : Test placebo sur dataset synthetique homoscedastique : $|\text{RMSE}_{\text{neutro}} - \text{RMSE}_{\text{reg}}| / \text{RMSE}_{\text{reg}} < 0.02$ a chaque taux de 10 a 70 %.
9. `test_9_grouping_score_uncertainty_linear_regression` : Le mode d'incertitude sur modele lineaire leve explicitement une `ValueError`.

---

## 4. Refonte du Chromosome Neutrosophique (Phase 2 — Triplets Continus par Groupe)

### Justification et Architecture
- **Probleme resolu** : Dans les versions anterieures, le chromosome comportait un triplet par ligne de donnees manquantes (soit des milliers a des dizaines de milliers de genes selon le taux), necessitant la vraie valeur inconnue de chaque ligne manquante lors de l'evaluation de fitness (fuite par construction).
- **Nouveau formalisme** :
  - Le chromosome $\theta \in [0, 1]^{3K}$ contient exactement $3K$ genes reels, decodes en matrice $K \times 3$ $(T_k, I_k, F_k)_{k=0}^{K-1}$ via `decode(theta, K)`. Sa longueur est rigoureusement constante et independante du taux de valeurs manquantes.
  - Les observations sont regroupees en $K$ groupes equilibres par quantiles (`quantile_edges` et `assign_groups`) calcules sur la validation interne $V$ a partir de `grouping_score`.
  - Deux modes de regroupement sont supportes par `grouping_score` :
    1. `"imputed"` (par defaut) : prediction du modele $s_i = \hat{x}_i$ (compatible avec l'ensemble des 14 regresseurs).
    2. `"uncertainty"` : ecart-type des predictions des arbres individuels pour les methodes d'ensemble (`RandomForest`, `ExtraTrees`).
  - Fonction de fitness vectorisee avec regularisation :
    $$\text{fitness}(\theta) = \frac{\text{RMSE}(x_{\text{true}}, c)}{\text{std}(x_{\text{true}}) + 10^{-12}} + \lambda |\text{PICP} - \text{target\_cov}| + \eta \cdot \frac{1}{K}\sum_{k=0}^{K-1} (T_k^2 + F_k^2)$$
  - Algorithme genetique continu vectorise `ga_fit` operant sur $\mathbb{R}^{3K}$ avec mutation gaussienne tronquee, croisement uniforme et elitisme.
- **Analyse de sensibilite a $K$ hors echantillon (`k_sensitivity.csv`)** :
  - Le split de validation interne $V$ est divise en deux moities $V_1$ et $V_2$.
  - La calibration du chromosome est realisee sur $V_1$, et la fitness out-of-sample est evaluee sur $V_2$ pour la grille $K \in \{3, 5, 8\}$.
  - Le jeu de test n'est jamais consulte pour selectionner ou evaluer $K$.
- **Visualisation par taux** :
  - Generation d'un trace multi-panneaux (`shift_uncertainty_by_group.png`) illustrant le shift de centre $\alpha T_k - \gamma F_k$ et l'indeterminacy $I_k$ pour chaque groupe a travers l'ensemble des taux de missingness (10% a 70%).


---

## 3. Alignement papier v2 (2026-11-04)

| Fichier | Modification |
| :--- | :--- |
| `config.json` | `drop_columns: ["cal_balance", "expected_burn"]` : `Calories_Burned = Calories - cal_balance` exactement et `expected_burn` est corrélé à r = 0,944 avec $f_{\max}$ (fuite). Les CSV de `results/compare/` ont été produits **avant** ce changement. |
| `neutro_protocol.py` | `drop_columns` appliqué dans `run_level` et `run_k_sensitivity` ; $f_{\max}$ converti en float (corrige l'échec sur `adult_numeric.csv`) ; $\alpha, \beta, \gamma$ lus dans `cfg["neutrosophic"]` (auparavant ignorés) ; baselines d'intervalle conformes calibrées sur V (`picp_conf`, `mpiw_conf`, `wis_conf` : split absolu ; `*_confg` : relatif par groupe) ; interval score de Winkler `wis_neutro`. |
| `grid_search_utils.py` | LightGBM `n_jobs=1` : avec `n_jobs=-1` dans des workers joblib, un run passait de 0,3 s à 336 s (sursouscription CPU). |
| `phase2_neutrosophic_ga.py` | Nouvelles colonnes dans les CSV de synthèse. |
| `scripts/experiments/run_multi_dataset.py` | Campagne 7 datasets × 14 régresseurs × 4 taux × 5 seeds (variable `BETA` pour la sensibilité à $\beta$). |
| `tests/test_neutro_protocol.py` | Tests 10 (quantile conforme, PICP/MPIW/Winkler) et 11 (`drop_columns`). |

---

## 4. Variante H1 : centre découplé + rétrécissement CV (2026-11-15)

Portage de la variante `decoupled_cv` (PR 4 de RNIS.Life_Style_Data). Le mode par défaut `joint` (v2.3) est inchangé.

| Fichier | Modification |
| :--- | :--- |
| `neutro_protocol.py` | `fitness.centre_mode` ∈ {`joint` (défaut), `decoupled`, `decoupled_cv`}. `decoupled` : (T, F) calibrés par le GA sur la seule RMSE de V (+ L2), puis I calibré avec la fitness complète (Winkler) à centre gelé. `decoupled_cv` : en plus, le déplacement α T − γ F est rétréci par ρ ∈ {0, .25, .5, .75, 1} choisi par 5-fold CV interne à V (plus petit ρ en cas d'égalité), puis I est ré-optimisé. Nouvelles fonctions `centre_fitness`, `fit_width_given_centre`, `fit_decoupled`, `cv_shrinkage` ; `run_level` renvoie `shrink_rho`. |
| `scripts/experiments/run_multi_dataset.py` | Variables `CENTRE_MODE` et `SEED0` (défaut 42) ; colonne `shrink_rho`. |
| `scripts/experiments/h1_criteria.py` | Critères H1 pré-déclarés (a)–(d) : gain médian, nombre de datasets, Holm, Wilcoxon + Friedman. |
| `results/h1_pilot/` | Pré-registration et pilote de développement (seeds 1042-1043), repris de la PR. |
| `results/h1_confirm/` | Campagne confirmatoire seeds 42-46, relancée dans ce dépôt. |
| `tests/test_neutro_protocol.py` | Tests 12 (`decoupled_cv` déterministe, ρ dans la grille, défaut `joint` inchangé) et 13 (`centre_mode` inconnu). |
