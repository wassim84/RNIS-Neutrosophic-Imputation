"""
splits.py
=========
Splits sans fuite pour des données i.i.d., groupées ou temporelles.

split_mode (fiche dataset) :
  - "random"  : train_test_split(test_size=0.25, random_state=seed), identique à v2.6 ;
  - "group"   : GroupShuffleSplit sur group_col (patient, joueur, pays) : un groupe n'est jamais
                à la fois dans le train et dans le test ;
  - "chrono"  : les 25 % de lignes les plus récentes (time_col) forment le test ; aucune ligne du
                futur n'entre dans l'apprentissage. Le split ne dépend pas de la seed : la variabilité
                entre seeds vient des masques et du GA.

Les mêmes règles s'appliquent à l'ensemble de validation V et aux folds internes du rétrécissement CV.
"""

import numpy as np
from sklearn.model_selection import (train_test_split, GroupShuffleSplit, KFold, GroupKFold)


def _order(df, idx, time_col):
    t = df.loc[idx, time_col].to_numpy()
    return idx[np.argsort(t, kind="stable")]


def holdout(df, idx, spec, seed, frac):
    """Coupe idx en (garde, tenu à l'écart) selon spec.split_mode ; frac = part tenue à l'écart."""
    idx = np.asarray(idx)
    mode = spec.split_mode
    if mode == "random":
        return train_test_split(idx, test_size=frac, random_state=seed)
    if mode == "group":
        groups = df.loc[idx, spec.group_col].to_numpy()
        gss = GroupShuffleSplit(n_splits=1, test_size=frac, random_state=seed)
        a, b = next(gss.split(idx, groups=groups))
        return idx[a], idx[b]
    if mode == "chrono":
        o = _order(df, idx, spec.time_col)
        cut = int(round(len(o) * (1.0 - frac)))
        return o[:cut], o[cut:]
    raise ValueError(f"split_mode inconnu : {mode}")


def outer_split(df, spec, seed, test_size=0.25):
    """Split train / test AVANT toute autre opération."""
    return holdout(df, np.arange(len(df)), spec, seed, test_size)


def inner_folds(df, idx, spec, seed, n_folds=5):
    """
    Folds internes à V (positions 0..len(idx)-1) pour le rétrécissement CV.
    random : KFold(shuffle, seed) comme cv_shrinkage v2.6 ; group : GroupKFold ;
    chrono : forward chaining (chaque fold de test suit dans le temps toutes ses lignes d'apprentissage).
    """
    idx = np.asarray(idx)
    pos = np.arange(len(idx))
    mode = spec.split_mode
    if mode == "random":
        return list(KFold(n_folds, shuffle=True, random_state=seed).split(pos))
    if mode == "group":
        groups = df.loc[idx, spec.group_col].to_numpy()
        k = min(n_folds, len(np.unique(groups)))
        return list(GroupKFold(k).split(pos, groups=groups))
    if mode == "chrono":
        t = df.loc[idx, spec.time_col].to_numpy()
        o = np.argsort(t, kind="stable")
        blocks = np.array_split(o, n_folds + 1)
        return [(np.concatenate(blocks[:j]), blocks[j]) for j in range(1, n_folds + 1)]
    raise ValueError(f"split_mode inconnu : {mode}")
