OSF DOI : `À COMPLÉTER après dépôt` · Commit archivé (Zenodo) : `À COMPLÉTER` · Version du brouillon : 2026-12-19

# Pré-enregistrement n° 2 — révision de « GA-Calibrated Neutrosophic Intervals for Regression-Based Imputation »

Ce document fixe, avant toute exécution de la campagne de révision, les datasets, les règles de fuite et d'exclusion, les méthodes, les mécanismes de données manquantes, les seeds, les taux, les métriques, les tests statistiques et les critères de décision. **Règle : aucun dataset, méthode, taux ou métrique listé ici ne peut être retiré ensuite. Tout ce qui est exécuté est rapporté.** Les résultats de la campagne actuelle (seeds 42–51, 7 datasets) sont conservés tels quels et deviennent les résultats des « 7 datasets d'origine ».

## 1. Datasets

### 1.1 Les 7 datasets d'origine

| Dataset | Cible | Variable masquée (f_max) | Colonnes supprimées |
|---|---|---|---|
| Life_Style_Data | Calories_Burned | Session_Duration (hours) | cal_balance, expected_burn |
| Concrete | strength | cement | — |
| Wine (white) | quality | alcohol | — |
| Wine (red) | quality | alcohol | — |
| Abalone | Rings | Shell_weight | — |
| California Housing (5 000 lignes, random_state = 42) | median house value | median_income | — |
| Adult | income | education.num | education |

Life_Style_Data : https://www.kaggle.com/datasets/jockeroika/life-style-data, licence Apache 2.0 (à confirmer sur la fiche, ainsi que l'auteur et la date de téléchargement). Indices d'un dataset synthétique : 20 000 lignes, âges non entiers (34,91 ans), colonnes de repas et d'exercices sans lien plausible avec la personne (voir Section 6.1 du papier).

### 1.2 Suite OpenML-CTR23 (D3)

Suite OpenML study 353 (35 datasets de régression), téléchargée par `openml.study.get_suite(353)`.

- **Exclusion** (règles fixées avant le téléchargement) : un dataset est exclu si (a) n < 500, (b) il reste moins de 3 variables numériques après la vérification de fuite (Section 2), ou (c) f_max a des valeurs manquantes natives. Les datasets exclus et la raison sont rapportés dans un tableau supplémentaire (`results/v2/datasets_ctr23.csv`).
- Sous-échantillonnage à 20 000 lignes au maximum (random_state = 42).
- f_max = variable numérique de plus grand |r de Pearson| avec la cible.
- Variables catégorielles : one-hot si au plus 10 modalités, supprimées sinon.

### 1.3 Six datasets ajoutés (D4)

| Dataset | Cible | Variable masquée | Colonnes supprimées (avant la séparation) |
|---|---|---|---|
| Diamonds (OpenML 42225) | price | carat | x, y, z ; cut, color, clarity encodées en entiers ordinaux |
| Ames Housing (OpenML 42165) | SalePrice | essai 1 : f_max par la règle (OverallQual) ; essai 2 : GrLivArea | Id ; toute colonne avec valeurs manquantes natives ; TotalBsmtSF ; pour l'essai 2 : 1stFlrSF, 2ndFlrSF, LowQualFinSF |
| Superconductivity (UCI 464) | critical_temp | f_max par la règle | toute variante de la même propriété que f_max avec \|r\| > 0,95 avec f_max |
| Seoul Bike Sharing (UCI 560) | Rented Bike Count | f_max par la règle (Temperature) | Date (remplacée par mois et jour de la semaine en entiers) ; Dew point temperature si \|r\| > 0,95 avec f_max |
| Bike Sharing, hour.csv (UCI 275) | cnt | f_max par la règle (temp) | instant, dteday, casual, registered, atemp |
| Combined Cycle Power Plant (UCI 294) | PE | f_max par la règle (AT) | aucune (témoin négatif) |

La forme multiplicative de l'intervalle suppose une variable masquée positive : la positivité de chaque variable masquée est vérifiée et rapportée dans le Tableau 1.

## 2. Règles de fuite (D5)

Appliquées à chaque dataset (anciens et nouveaux), avant la séparation train / test, sur les variables numériques :

- **R1.** Supprimer toute variable j ≠ f_max avec $|r(j, f_{max})| > 0{,}98$ ou $|r(j, y)| > 0{,}98$.
- **R2.** Supprimer toute variable j pour laquelle une régression linéaire de la cible, ou de f_max, sur $\{j, k\}$ (k une autre variable) donne $R^2 > 0{,}999$. Le $R^2$ à deux variables est calculé en forme close à partir des corrélations ; quand une paire est signalée, on supprime le membre présent dans le plus de paires signalées (à égalité, celui de plus grand |r| avec la variable expliquée), puis on recalcule.

Chaque colonne supprimée est consignée dans `results/v2/leakage_log.csv` et rapportée dans le Tableau 1.

**Amendement proposé, à valider avec l'encadrant avant le dépôt.** Sur les 7 datasets d'origine, R1–R2 ne retrouvent que cal_balance. Elles ne voient ni expected_burn (Life_Style : expected_burn = 2 × Session_Duration × Burns Calories (per 30 min), un produit) ni education (Adult : codage bijectif non ordonné de education.num). Deux règles ajoutées retrouvent exactement les suppressions déjà faites sur les 7 datasets :

- **R2-log.** R2 appliquée aux logarithmes des variables strictement positives (produits et ratios).
- **R3.** Dépendance fonctionnelle : une variable discrète (au plus 50 modalités) qui détermine exactement f_max ou la cible.

## 3. Protocole d'un essai

Séparation train / test 75 / 25 (random_state = seed) avant toute autre opération ; masquage de f_max dans train et test séparément ; V = 20 % des lignes d'entraînement observées. Toutes les méthodes sont ajustées sur les lignes d'entraînement observées hors de V, calibrées sur V le cas échéant, et évaluées uniquement sur les lignes de test masquées. La cible n'est jamais une entrée. Une même seed sert à tout au sein d'un essai.

## 4. Méthodes

### 4.1 Imputation ponctuelle

1. Moyenne (référence naïve).
2. KNNImputer(n_neighbors = 5, weights = 'distance') sur variables standardisées (D8).
3. MICE : IterativeImputer(BayesianRidge(), sample_posterior = True, max_iter = 10, random_state = seed × 100 + j), m = 20 ; point = moyenne des 20 tirages (D6).
4. missForest : IterativeImputer(RandomForestRegressor(n_estimators = 100), max_iter = 10, initial_strategy = 'mean') (D7).
5. Régression (régresseur réglé, variables sélectionnées par GA-FS).
6. Calibration scalaire avec rétrécissement : $\hat{x}\,(1 + \rho^{*}(c_k - 1))$, $c_k$ de l'Éq. (8), $\rho \in \{0;\,0{,}25;\,0{,}5;\,0{,}75;\,1\}$ choisi par la même validation croisée à 5 plis dans V que le centre neutrosophique (D11).
7. Centre neutrosophique (étapes 1–2 de la méthode, avec rétrécissement CV).
8. Centre en forme close : $s_k = \sum \hat{x}(x - \hat{x}) / (\sum \hat{x}^2 + \lambda')$, borné à $[-0{,}1;\,0{,}1]$, avec $\lambda' = 2\,n\,\mathrm{sd}(x_V)\,\mathrm{RMSE}_0\,\eta / (K\alpha^2)$ (pénalité équivalente au terme η, linéarisée en $s = 0$) (D12).

### 4.2 Intervalles

1. Intervalle neutrosophique (étape 3, GA, score de Winkler).
2. Split-conformal (quantile fini $\lceil (n_V+1)(1-a) \rceil / n_V$).
3. Group-conformal (même quantile fini, par groupe, erreur relative).
4. **EQ-group** (D10) : $h_k$ = quantile empirique 0,90 (method = 'higher') de $|x_V - \hat{x}_V| / |\hat{x}_V|$ dans le groupe k, sans correction pour échantillon fini ; intervalle $\hat{x} \pm h_k|\hat{x}|$.
5. **EQ-group pondéré** (ajout proposé) : même quantile pondéré par $|\hat{x}_V|$. C'est le minimiseur exact du score de Winkler de $\hat{x} \pm h|\hat{x}|$ ; les deux coïncident quand $|\hat{x}|$ varie peu dans le groupe.
6. CQR : LGBMRegressor quantile 0,05 et 0,95 sur fit, correction conforme sur V, a = 0,10 (D9).
7. MICE-PI : percentiles 5 et 95 des 20 tirages MICE (D6).
8. Étape 3 par L-BFGS-B (bornes [0, 1], initialisation $I_k = 0{,}5$), même objectif de Winkler (D12).
9. NSGA-II sur la partition (D19) : pymoo NSGA2(pop_size = 40), 100 générations ; variables K ∈ {2, …, 8}, K − 1 niveaux de quantile triés, K valeurs $I_k$ ; objectifs MPIW / SD(x_V) et |PICP − 0,90| en CV à 5 plis dans V.

### 4.3 Régresseurs (D13)

Ridge, KNN, RandomForest, LightGBM, SVR, MLP, réglés par GridSearchCV(cv = 5, scoring = 'neg_root_mean_squared_error') sur les lignes fit uniquement, avec les grilles de la directive D13. Les résultats à 14 régresseurs de la campagne actuelle passent en matériel supplémentaire.

## 5. Mécanismes, seeds, taux (D14–D16)

- MCAR ; MAR : $p_i = \sigma(a + 2 z_i)$, z = variable observée standardisée la plus corrélée à f_max (hors cible), a par dichotomie pour mean($p_i$) = r ; MNAR (auto-masquage) : même formule avec z = f_max standardisée, présenté comme test de résistance.
- Seeds confirmatoires : 100–109 (10 seeds). Taux : 10, 30, 50, 70 %.
- Campagne principale : tous les datasets inclus × 6 régresseurs × 4 taux × 10 seeds × {MCAR, MAR}. MNAR : 7 datasets d'origine + 6 datasets de D4. Si le temps estimé dépasse deux semaines de calcul, CTR23 passe à 5 seeds (jamais moins de datasets).
- Masquage multi-variables (D15) : Diamonds, Ames, California, Concrete, Wine (white) ; les 3 variables de plus grand |r| avec la cible, chacune en MCAR au taux r, imputées une par une par |r| décroissant (moyenne pour les autres variables masquées) ; chaque variable rapportée séparément.
- Ablations (D18) : 7 datasets d'origine, seeds 100–104, MCAR, six régresseurs : GA-FS activé / désactivé ; K ∈ {1, 3, 5, 8} ; score de regroupement x̂ vs |résidu| prédit par RandomForest hors pli ; suppression de l'exécution intermédiaire du GA de l'étape 3.
- NSGA-II (D19) : 7 datasets d'origine + 6 de D4, LightGBM et Ridge, seeds 100–104, MCAR 30 %.

## 6. Métriques (D21) et diagnostics (D17)

- Ponctuel : RMSE, MAE, NRMSE = RMSE / SD(vraies valeurs masquées), R², $\Delta = 100\,(\mathrm{RMSE}_{reg} - \mathrm{RMSE}_{méthode}) / \mathrm{RMSE}_{reg}$.
- Biais par région : erreur signée moyenne par décile de la vraie valeur.
- Distribution : Var(imputé) / Var(vrai), Wasserstein-1, |Δ corr| moyen entre f_max et les autres variables.
- Intervalle : PICP, PICP par groupe (minimum = pire groupe), MPIW, NMPIW = MPIW / étendue(x_test), score de Winkler (a = 0,10).
- Aval : RMSE de test du modèle cible ; pour Ridge, biais relatif du coefficient de f_max par rapport au modèle sur données complètes.
- Méthode : ρ*, $s_k$, $I_k$, $D_{het}$, $D_{bias}$, $D_{ratio}$, meilleure fitness du GA par génération.
- Coût : secondes réelles par méthode et par essai.
- Diagnostics sur V avant calibration : $D_{het}$ = Spearman(|e|, |x̂|) ; $D_{bias}$ = |1 − b|, b pente MCO de $x_V$ sur $\hat{x}_V$ ; $D_{ratio}$ = médiane |e| du groupe supérieur / du groupe inférieur.

## 7. Tests statistiques (D22)

- Unité d'analyse : cellule (dataset, régresseur, taux, mécanisme) moyennée sur les seeds.
- Par dataset : Wilcoxon apparié bilatéral vs régression, correction de Holm sur les datasets.
- Entre datasets : Friedman + diagramme de différence critique de Nemenyi (autorank), un bloc par dataset, séparément pour la NRMSE et pour le score de Winkler.
- Tailles d'effet : Δ médian avec IC bootstrap à 95 % (10 000 rééchantillonnages des cellules) ; victoires / égalités / défaites, égalité = |Δ| < 0,1 %.

## 8. Critères de décision

**H1 (D23)** est confirmée si le Δ médian sur toutes les cellules est > 0, que son IC bootstrap à 95 % exclut 0, et que le centre neutrosophique est mieux classé que la calibration scalaire avec rétrécissement dans le diagramme CD.

**H3 (D23)** est confirmée si l'intervalle neutrosophique a un score de Winkler médian inférieur à EQ-group, CQR et group-conformal, avec une PICP du pire groupe ≥ 0,85.

**Rôle du GA (D20).**
- Si la médiane de WIS_GA / WIS_EQ-group sur toutes les cellules est dans [0,99 ; 1,01], l'étape 3 est remplacée par EQ-group et le GA n'est présenté que pour la recherche de partition NSGA-II.
- Si la médiane de $|s_k(\mathrm{GA}) - s_k(\text{forme close})| < 0{,}005$, l'étape 1 est remplacée par la forme close.
- Si NSGA-II ne domine pas les points conformes sur au moins la moitié des datasets, « GA » est retiré du titre.

**Analyse conditionnelle (D24).** Spearman entre Δ et chacun de $D_{het}$, $D_{bias}$, $D_{ratio}$ ; séparation à la médiane du meilleur diagnostic, Δ médian (IC) dans chaque moitié. Le seuil est fixé sur les 7 datasets d'origine et évalué uniquement sur CTR23 + D4.
