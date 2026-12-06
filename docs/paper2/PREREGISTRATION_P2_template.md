# Pré-déclaration, papier 2 (MODÈLE à compléter puis committer AVANT la campagne confirmatoire)

Date et commit du code gelé :
Fiches datasets gelées (configs/paper2/datasets/*.json, hash git) :

## Données
- Datasets (8) et rôle de chacun :
- f_max / f_max2 et colonnes retirées (copier fmax_report.md) :

## Protocole
- configs/paper2/base.json, variante `main`, `--masked both` ; seeds confirmatoires 42-46 ; seeds de développement 1042-1043 (pilote, exclues de l'analyse)
- Mécanismes MCAR, MAR, MNAR (s = 1) ; taux 10 à 70 % ; 14 régresseurs

## Hypothèses et règles de décision
- H1 : gain RMSE médian neutro vs régression > 0, Wilcoxon unilatéral sur les médianes par dataset (MCAR), seuil 0,05
- H2 : signe du gain sous MAR et MNAR ; règle :
- H3 : WIS neutro rang 1 contre conformes et CQR ; règle :
- H4 : comparaison descriptive avec MICE, missForest, KNN, GAIN
- H5 : RMSE de f_max en `both` vs `fmax` ; marge de non-infériorité :

## Analyses secondaires (non confirmatoires)
- Ablations P4, P6, P7 ; manquants réels (modèle aval)
