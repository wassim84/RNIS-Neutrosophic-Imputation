---
title: "RNIS, deuxième papier : plan de travail"
subtitle: "Code, campagne, rédaction et calendrier (6 décembre 2026)"
---

# 1. Objet

Le deuxième papier reprend la méthode du papier v2.6 sans la changer (GA neutrosophique à $3K$ gènes, terme de Winkler, centre découplé avec rétrécissement CV, GA-FS) et réalise les travaux que v2.6 annonce sans les faire (pistes P1 à P11 du document *RNIS_Papier2_Datasets_Proposes.docx*). Les nouveaux datasets servent de réplication indépendante.

**« 2 colonnes f_max » (confirmé par Wassim le 6 décembre 2026) : masquer et imputer deux features à la fois.** Il s'agit de $f_{max}$, la plus corrélée à la cible, et de $f_{max2}$, la suivante, avec la condition $|\rho(f_{max2}, f_{max})| \le 0{,}94$. Le code accepte une ou deux colonnes (`masked_features` dans chaque fiche, option `--masked fmax` pour revenir à une seule, utilisée pour H5).

# 2. Contributions et hypothèses à pré-déclarer

| Code | Piste | Ce que fait le papier 2 |
|---|---|---|
| P1 | Réplication | 8 nouveaux datasets, seeds confirmatoires 42 à 46, seeds de développement 1042 et 1043 |
| P2 | MAR / MNAR | trois mécanismes au même taux (section 4.1) |
| P3 | Baselines modernes | MICE, missForest, KNN, CQR sur les mêmes masques ; GAIN à brancher |
| P4 | GA-FS on/off | variante `no_gafs` |
| P5 | Réglage des hyperparamètres | reste hors campagne principale (coût), à traiter en limite ou en annexe |
| P6 | Sensibilité K, grille de $\rho$, nombre de folds | variantes `K1`, `K3`, `K8`, `folds3`, `folds10`, `rho_fine` |
| P7 | Rétrécissement CV de la calibration scalaire | variante `scalar_shrink` |
| P8 | Run GA redondant | supprimé : même $\theta^*$, coût réduit (test d'équivalence) |
| P9 | Plusieurs features masquées, 7 taux | $f_{max}$ et $f_{max2}$, 7 taux de 10 à 70 % par pas de 10 (le papier 1 n'en avait que 4 : 10, 30, 50, 70), plus 6 couples de taux asymétriques (section 4.3) |
| P10 | Variante row-wise | non incluse : à décider (section 8) |
| P11 | Manquants réels | 6 datasets sur 8 en ont ; évaluation directe sur les masques simulés, indirecte par le modèle aval |

Hypothèses proposées pour la pré-déclaration (fichier `PREREGISTRATION_P2.md` à committer avant la campagne confirmatoire, comme pour H1 en v2.6) :

- **H1 (réplication)** : le gain médian de RMSE du centre neutrosophique sur la régression est positif sur les nouveaux datasets, test de Wilcoxon unilatéral sur les médianes par dataset, $p < 0{,}05$, sous MCAR.
- **H2 (mécanismes)** : le signe du gain reste positif sous MAR et sous MNAR ; on rapporte aussi la perte absolue de RMSE quand on passe de MCAR à MNAR.
- **H3 (intervalles)** : le WIS neutrosophique est de rang 1 contre les intervalles conformes et CQR.
- **H4 (baselines)** : comparaison descriptive de RNIS (meilleur régresseur choisi sur V) avec MICE, missForest, KNN et GAIN. Pas d'hypothèse directionnelle : MICE et missForest sont des références fortes.
- **H5 (deux features)** : imputer $f_{max2}$ en plus ne dégrade pas l'imputation de $f_{max}$ (comparaison `main_both` contre `main_fmax`).

# 3. Datasets retenus

Huit datasets, deux par domaine demandé, plus Diabetes comme contrôle en petit $n$ (optionnel). Les $f_{max}$ marquées « miroir » ont été calculées ici par `leakage.py` sur un miroir GitHub ; les autres sont à calculer chez vous avec `prepare_datasets.py --update-specs`.

| Dataset | Domaine | Cible | $f_{max}$ / $f_{max2}$ | Split | NA réels | État |
|---|---|---|---|---|---|---|
| Parkinsons Telemonitoring | Médical | total_UPDRS | age / PPE | par patient | non | miroir agrégé, $|\rho| = 0{,}31$ seulement : à refaire sur UCI |
| NHANES 2013-2014 | Santé publique | HbA1c (LBXGH) | glucose à jeun LBXGLU / tour de taille | aléatoire | oui (MAR) | à calculer |
| Body Performance | Sport | broad_jump_cm | gripForce / sit-ups_counts | aléatoire | non | miroir partiel (2 049 lignes sur 13 393), $|\rho| = 0{,}74$ |
| Lahman Batting (1920+) | Sport | R | H / RBI | par joueur | oui (SF, IBB, GIDP, CS) | paquet CRAN, $|\rho| = 0{,}93$ ; AB retiré |
| Communities and Crime | Économie | ViolentCrimesPerPop | PctKids2Par / PctIlleg | aléatoire | oui (police) | à calculer |
| Ames Housing | Immobilier | SalePrice | Gr_Liv_Area / Garage_Area | aléatoire | oui | paquet CRAN, $|\rho| = 0{,}71$ ; composantes de surface retirées |
| CNNpred (S&P 500) | Bourse | rendement du jour | WFC / JPM | chronologique | oui (jours fériés) | dépôt des auteurs, $|\rho| = 0{,}78$ |
| FRED-MD | Macro-économie | INDPRO (Δlog) | à calculer | chronologique | oui | à calculer |
| Diabetes (contrôle) | Médical | progression | bmi / s5 | aléatoire | non | scikit-learn, $|\rho| = 0{,}59$ |

Trois fuites ont été trouvées pendant les tests, et la vérification les attrape maintenant automatiquement :

1. **Ames.** $\text{Gr\_Liv\_Area} = \text{1st\_Flr\_SF} + \text{2nd\_Flr\_SF} + \text{Low\_Qual\_Fin\_SF}$ exactement. Au test de fumée, MICE retrouvait $f_{max}$ avec une RMSE de 0. Les trois composantes sont dans `drop_columns`, et `leakage.py` signale désormais toute $f_{max}$ qui est une combinaison linéaire quasi exacte des autres features ($R^2 \ge 0{,}999$).
2. **CNNpred.** Les colonnes ROC contiennent le rendement du jour (la cible), et les indices et futures américains ont $|\rho| > 0{,}9$ avec la cible. Tous sont retirés : la tâche devient la reconstruction du S&P 500 à partir des grandes actions, des marchés étrangers, des taux et des matières premières.
3. **Lahman.** $|\rho(\text{AB}, \text{H})| > 0{,}94$ (règle v2.6 du doublon de $f_{max}$) : AB est retiré.

**Parkinsons (décidé le 6 décembre 2026) : gardé comme cas « $f_{max}$ faible ».** $f_{max}$ = age, avec $|\rho| \approx 0{,}31$ sur le miroir, à recalculer sur le fichier UCI. NHANES couvre déjà la santé avec une $f_{max}$ forte, et ce cas montre ce que fait la calibration quand la régression ne bat presque pas la moyenne.

# 4. Protocole

## 4.1 Mécanismes de missingness

Pour une colonne masquée $x$ et un taux $r$, chaque ligne $i$ est masquée avec la probabilité $p_i$ :

$$p_i^{\text{MCAR}} = r, \qquad p_i^{\text{MAR}} = \sigma\!\left(s\,z_i^{(d)} + b\right), \qquad p_i^{\text{MNAR}} = \sigma\!\left(s\,z_i^{(x)} + b\right),$$

où $z^{(d)}$ est la valeur standardisée d'un driver toujours observé, $z^{(x)}$ celle de la colonne masquée elle-même, $s = 1$ et $b$ est calibré par bisection pour que $\frac{1}{n}\sum_i p_i = r$. Les trois mécanismes ont donc le même taux attendu. Les masques sont tirés séparément sur le train et sur le test ; une valeur manquante réelle n'est jamais « masquée ».

## 4.2 Ce qui reste identique à v2.6

Split externe 75/25 avant toute opération ; V = 20 % des lignes observées du train ; StandardScaler, GA-FS et imputeur appris sur le train hors V ; groupes par quantiles du score imputé ; centre découplé, rétrécissement $\rho \in \{0; 0{,}25; 0{,}5; 0{,}75; 1\}$ par 5 folds internes à V, puis $I_k$ par Winkler ; test lu seulement à l'évaluation. Le test `tests/paper2/test_equivalence_v26.py` vérifie que le nouveau code redonne exactement les chiffres de `run_level` de v2.6 dans le cas d'une seule feature, MCAR, split aléatoire.

## 4.3 Ce qui change

- **Deux features masquées.** Chaque colonne a son propre imputeur, ses groupes et son $\theta^*$. Les features d'imputation excluent toutes les colonnes masquées (choix simple et sans fuite ; une version enchaînée de type MICE est une extension possible).
- **Taux asymétriques (proposition de Wassim, 6 décembre 2026).** $f_{max}$ et $f_{max2}$ peuvent être masquées à des taux différents, par exemple $r_1 = 10\,\%$ et $r_2 = 20\,\%$ (`--rates 10:20`). La grille complète a $7 \times 7 = 49$ couples, soit 42 hors diagonale. On retient la diagonale (7 taux identiques) et 6 couples asymétriques : $(10, 30)$, $(30, 10)$, $(10, 70)$, $(70, 10)$, $(30, 70)$, $(70, 30)$ (`--rate-design asymmetric`, liste dans `base.json`). Chaque couple est pris dans les deux sens, ce qui sépare l'effet « quelle feature manque le plus » de l'effet « combien manque au total ». Question étudiée : la précision sur $f_{max}$ dépend-elle du taux de $f_{max2}$ ? Comme les features d'imputation excluent les deux colonnes masquées, la réponse attendue est non pour le centre, mais le modèle aval peut en dépendre.
- **Données dépendantes.** Split par patient (Parkinsons) ou par joueur (Lahman) avec `GroupShuffleSplit`, et split chronologique pour CNNpred et FRED-MD. La même règle s'applique à V et aux folds du rétrécissement (forward chaining en chronologique).
- **Manquants réels.** Les features avec NA passent par une médiane apprise sur le train hors V. Une $f_{max}$ manquante pour de vrai est imputée pour le modèle aval mais jamais évaluée directement, faute de vérité terrain.
- **Baselines (P3).** Elles tournent une fois par (dataset, mécanisme, taux, seed) sur les mêmes masques : Mean, Median, Most Frequent, KNN, MICE (une imputation, sans pooling de Rubin), missForest (IterativeImputer + RandomForest), CQR (quantiles 5 % et 95 % par HistGradientBoosting, conformalisés sur V). GAIN a un emplacement (`gain_impute`) à remplir en PyTorch.

## 4.4 Métriques

RMSE, MAE et $R^2$ sur les cellules masquées du test ; gain $= 100\,(\text{RMSE}_{\text{reg}} - \text{RMSE}_{\text{neutro}})/\text{RMSE}_{\text{reg}}$ ; PICP, MPIW et WIS à 90 % ; RMSE du modèle aval sur la cible ; part des runs avec $\rho = 0$.

# 5. Code (branche `claude/project-thread-21g7vg`, partie de `h1-decoupled-cv`)

```
configs/paper2/base.json              protocole + axes de la campagne + variantes d'ablation
configs/paper2/smoke.json             GA réduits, pour tester vite (jamais pour le papier)
configs/paper2/datasets/<Nom>.json    une fiche par dataset (cible, f_max, split, fuites, licence)
src/rnis/paper2/missingness.py        MCAR / MAR / MNAR vectorisés, taux calibré
src/rnis/paper2/splits.py             splits aléatoire, groupé, chronologique (+ V et folds internes)
src/rnis/paper2/protocol.py           run_level_multi (deux features, NA réels, P7, P8)
src/rnis/paper2/baselines.py          Mean ... missForest, CQR, emplacement GAIN
src/rnis/paper2/leakage.py            choix de f_max, f_max2, driver MAR et détection des fuites
src/rnis/paper2/prepare.py            fichiers bruts -> CSV numériques
scripts/paper2/download_datasets.py   téléchargements (source officielle, puis miroir GitHub)
scripts/paper2/prepare_datasets.py    préparation + rapport data/paper2/fmax_report.md
scripts/paper2/run_campaign.py        campagne parallèle, reprise automatique après coupure
scripts/paper2/estimate_runtime.py    estimation de durée à partir des temps v2.6
scripts/paper2/analyze_campaign.py    tables A, B, C et tests (Wilcoxon, Friedman)
tests/paper2/                         équivalence v2.6, taux des masques, splits sans fuite, fuites
```

Commandes, dans l'ordre, sur votre PC :

```
pip install pyreadr                                  # lecture des fichiers R (Lahman, Ames)
python scripts/paper2/download_datasets.py
python scripts/paper2/prepare_datasets.py --update-specs
python -m pytest tests/paper2
python scripts/paper2/run_campaign.py --phase pilot --nj 8
python scripts/paper2/run_campaign.py --phase confirm --dry-run
python scripts/paper2/run_campaign.py --phase confirm --nj 8
python scripts/paper2/run_campaign.py --phase confirm --rate-design asymmetric --nj 8
python scripts/paper2/run_campaign.py --phase confirm --variant main --masked fmax --no-baselines --nj 8
python scripts/paper2/analyze_campaign.py results/paper2/confirm/main_both
```

État vérifié ici : 17 tests passent (dont l'équivalence exacte avec v2.6), les 13 tests v2.6 passent toujours, et une campagne de fumée a tourné de bout en bout sur 6 datasets × 3 mécanismes avec les baselines (108 tâches, 4 min 20 s sur 4 cœurs avec des GA réduits). Ses chiffres ne servent qu'à vérifier le code. Ils montrent tout de même le comportement attendu : la RMSE augmente de MCAR à MAR puis à MNAR (Lahman, H : 14,6 puis 16,3 puis 16,8).

# 6. Durée de la campagne

**Les 6 h 33 de v2.6 sont la somme des durées des runs** (colonne `time_s` de `results/h1_confirm/all_runs.csv`, 1 960 runs). C'est un temps séquentiel ; la durée murale a été plus courte, car 4 runs tournaient en parallèle. Le script `estimate_runtime.py` ajuste $\log t = a_{\text{régresseur}} + b \log n + c \log p$ sur ces 1 960 runs, puis l'applique aux nouveaux datasets :

| Bloc | Tâches | Temps séquentiel | Durée murale, 8 cœurs |
|---|---|---|---|
| Pilote (2 seeds, taux 30 et 70, 2 features) | 1 440 | ≈ 9 h | ≈ 1 h |
| Confirmatoire (8 datasets × 3 mécanismes × 7 taux × 5 seeds × 14 régresseurs, 2 features, baselines) | 12 600 | ≈ 83 h | ≈ 12 h |
| Couples de taux asymétriques (6 couples × 3 mécanismes × 5 seeds × 14 régresseurs, baselines) | 10 800 | ≈ 74 h | ≈ 11 h |
| Variante $f_{max}$ seule (H5) | 11 760 | ≈ 32 h | ≈ 5 h |
| Ablations P4, P6, P7 (9 variantes, MCAR, 4 taux, 5 régresseurs) | 7 200 | ≈ 14 h | ≈ 2 h |
| **Total** | | **≈ 215 h** | **≈ 31 h** |

Pour comparaison, la grille complète des 42 couples asymétriques coûterait à elle seule ≈ 520 h séquentielles, soit ≈ 77 h (plus de 3 jours) sur 8 cœurs, pour un gain d'information faible. Les couples restreints au seul MCAR coûtent ≈ 4 h.

C'est une estimation ; le pilote donnera les vrais temps (le script affiche le temps restant pendant la campagne). Avec une marge × 2 ou × 3, comptez **3 à 4 jours de machine**, à lancer de nuit et sur un week-end. Si la campagne est coupée, relancer la même commande reprend là où elle s'est arrêtée.

Sur votre PC : **les 8 cœurs sont la vraie limite, pas la mémoire.** Un run prend moins de 1 Go, donc 1 TB de RAM n'accélère rien. Gardez `--nj 8` ; le script fixe déjà un seul thread BLAS par run et `n_jobs = 1` dans les modèles, ce qui évite que les runs se gênent (sans cela, MICE était 30 fois plus lent pendant le test). Les régresseurs les plus lents sont MLP, SVR et CatBoost, qui passent en premier dans la file.

# 7. Calendrier proposé

| Semaine | Dates | Travail |
|---|---|---|
| 1 | 7 au 13 déc. | Télécharger et préparer les 8 datasets, relire `fmax_report.md`, figer les fiches ; brancher GAIN ; rédiger `PREREGISTRATION_P2.md` |
| 2 | 14 au 20 déc. | Pilote (seeds 1042 et 1043, ≈ 1 h machine) ; vérifier K, la force $s$ du MAR/MNAR et les temps ; committer la pré-déclaration AVANT le confirmatoire |
| 3 | 21 au 27 déc. | Confirmatoire, couples asymétriques, variante $f_{max}$ seule, ablations (≈ 31 h machine, 3 à 4 jours avec marge) |
| 4 | 28 déc. au 3 janv. | Analyse, tables A à C, figures (gain par mécanisme, WIS, baselines, $\rho$) |
| 5 à 7 | 4 au 24 janv. | Rédaction à partir de v2.6 : méthode reprise et résumée, nouvelles sections Datasets, Mécanismes, Baselines, Résultats |
| 8 | 25 au 31 janv. | Relecture, références, version FR, soumission |

Soit environ **8 semaines**, dont 3 à 4 jours de calcul : la rédaction et l'analyse prennent l'essentiel du temps.

# 8. Risques et décisions ouvertes

- **Licences** : Body Performance (miroir Kaggle) et Ames (pas de licence affichée) sont à vérifier ; NHANES est du domaine public, UCI est en CC BY 4.0.
- **Parkinsons** : gardé comme cas « $f_{max}$ faible » ; si le gain est nul, c'est un résultat à rapporter, pas une raison de retirer le dataset.
- **FRED-MD** : la liste des sous-indices de production retirés (fuite quasi comptable vers INDPRO) est à relire après le calcul de $f_{max}$.
- **NHANES** : les poids de sondage ne sont pas utilisés ; c'est une limite à déclarer.
- **P5 (Grid Search)** et **P10 (row-wise)** ne sont pas dans la campagne principale. P5 multiplierait le coût par 10 à 50 ; P10 demande une évaluation séparée. Je propose de les garder pour un troisième papier ou une annexe.
- **MAR / MNAR** : $s = 1$ est un choix ; une sensibilité $s \in \{0{,}5; 2\}$ sur un ou deux datasets peut aller en annexe.
