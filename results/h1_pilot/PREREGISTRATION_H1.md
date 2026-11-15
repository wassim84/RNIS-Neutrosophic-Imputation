# Pré-déclaration H1 (campagne confirmatoire, rédigée AVANT de lancer les seeds 42-46)

Date : 2026-11-14.

## Ce qui a été fait avant
- Pilote de développement uniquement sur les seeds 1042-1043, datasets Concrete, Wine_red, Abalone
  (fichiers res_*_{joint,decoupled,decoupled_cv}.csv de ce dossier). Les seeds 42-46 de la v2.3 ont
  servi à constater l'échec de H1 (variante `joint`), pas à régler la nouvelle variante.

## Méthode évaluée (variante principale, unique)
`centre_mode = "decoupled_cv"` (src/rnis/core/neutro_protocol.py) :
1. (T_k, F_k) calibrés par le GA sur la seule RMSE de V (+ L2, eta = 0.01) ;
2. rétrécissement rho ∈ {0, .25, .5, .75, 1} du déplacement alpha*T - gamma*F, choisi par 5-fold CV
   interne à V (plus petit rho en cas d'égalité) ; T et F sont multipliés par rho ;
3. I_k calibrés par le GA (fitness Winkler, lambda = 0.2), centre gelé.
Réglages inchangés : beta = 1, alpha = gamma = 0.1, K = 5, pop = 30, gens = 50, val_frac = 0.2.

## Protocole confirmatoire (inchangé par rapport à la v2.3)
7 datasets, 14 régresseurs, taux 10/30/50/70 %, seeds 42-46 (1 960 runs). Masque MCAR sur f_max seul.

## Critère de décision pour H1 (fixé à l'avance)
- Test principal : Friedman sur les 7 datasets (rangs moyens des RMSE d'imputation regression vs
  neutro vs scalaire), puis comparaison neutro vs regression (Wilcoxon apparié sur les 7 moyennes
  par dataset, unilatéral, alpha = 0.05).
- Par dataset : Wilcoxon apparié sur les 56 cellules (régresseur x taux), bilatéral, Holm sur 7.
- H1 est déclarée SOUTENUE si (a) la médiane globale du gain RMSE est > 0, (b) le gain médian est > 0
  sur au moins 5 des 7 datasets, (c) aucun dataset ne présente une dégradation significative
  (Holm p < 0.05 avec gain médian < 0), et (d) le test agrégé neutro vs regression est significatif.
  Sinon : partiellement soutenue (a et c vraies) ou non soutenue.
- Aucun dataset, taux, régresseur ou métrique ne sera retiré après coup. MAE et R2 rapportés en annexe.
