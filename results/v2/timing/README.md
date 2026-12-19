# D16 — chronométrage d'un essai complet (Life_Style, 20 000 lignes, MCAR 30 %, seed 100)

Machine : conteneur 4 cœurs, un essai à la fois (n_jobs = 1). Secondes réelles par essai complet (toutes les méthodes D6–D12, régresseur réglé par GridSearchCV, métriques D21, évaluation aval) :

| Régresseur | Ridge | KNN | RandomForest | LightGBM | SVR | MLP | Total |
|---|---|---|---|---|---|---|---|
| s / essai | 22 | 23 | 324 | 54 | 236 | 119 | 778 |

Postes lourds : GridSearch RF (205 s) et aval RF (97 s), GridSearch SVR (172 s), GridSearch MLP (92 s), missForest (17 s, indépendant du régresseur, donc à calculer une seule fois par (dataset, taux, mécanisme, seed)).

Extrapolation (borne haute, tous les datasets à 20 000 lignes) : 778 s × 4 taux × 10 seeds × 2 mécanismes ≈ 17 h-cœur par dataset ; environ 15 h en ne calculant les imputeurs qu'une fois. Pour ~43 datasets : ≈ 650 h-cœur, soit ≈ 7 jours sur 4 cœurs, ≈ 3,5 jours sur 8 cœurs, avant MNAR, D15, D18 et NSGA-II. Les datasets plus petits réduisent fortement ce total ; à revoir une fois la liste CTR23 connue.
