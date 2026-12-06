"""
rnis.paper2
===========
Squelette du deuxième papier RNIS (branche h1-decoupled-cv comme base).

Modules
-------
registry     : fiches des datasets (configs/paper2/datasets/*.json) -> DatasetSpec
prepare      : fichiers bruts téléchargés -> CSV numériques (data/paper2/<nom>.csv)
leakage      : classement des candidates f_max et détection des colonnes qui fuient
missingness  : masques MCAR / MAR / MNAR vectorisés, taux calibré
splits       : splits aléatoire, groupé (patient, joueur) ou chronologique, y compris V et les folds internes
baselines    : Mean / Median / Most Frequent, MICE, missForest, KNN, GAIN (emplacement), CQR
protocol     : run_level_multi = protocole v2.6 (Winkler + centre découplé + rétrécissement CV)
               généralisé à plusieurs features masquées, aux trois mécanismes et aux manquants réels
"""
