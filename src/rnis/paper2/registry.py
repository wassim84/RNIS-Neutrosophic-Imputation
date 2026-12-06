"""
registry.py
===========
Fiches des datasets du deuxième papier : un fichier JSON par dataset dans configs/paper2/datasets/.

Champs principaux
-----------------
name, domain, csv            : nom court, domaine, CSV numérique produit par prepare.py
target                       : cible du modèle aval
masked_features              : colonnes masquées puis imputées ; la première est f_max.
                               Deux colonnes = protocole « 2 features masquées » (f_max et la suivante).
drop_columns                 : colonnes retirées avant tout split (fuites documentées)
id_columns                   : identifiants conservés pour le split mais exclus des features
split_mode                   : "random" | "group" | "chrono" (voir splits.py)
group_col / time_col         : colonne de groupe (patient, joueur) ou de temps
mar_driver                   : {colonne masquée: feature toujours observée qui pilote le MAR}
native_missing               : True si le dataset a des valeurs manquantes réelles (piste P11)
subsample                    : nombre de lignes tirées (seed 42) si le dataset est trop grand
"""

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

REPO = Path(__file__).resolve().parents[3]
SPEC_DIR = REPO / "configs" / "paper2" / "datasets"


@dataclass
class DatasetSpec:
    name: str
    domain: str
    csv: str
    target: str
    masked_features: List[str]
    drop_columns: List[str] = field(default_factory=list)
    id_columns: List[str] = field(default_factory=list)
    split_mode: str = "random"
    group_col: Optional[str] = None
    time_col: Optional[str] = None
    mar_driver: Dict[str, str] = field(default_factory=dict)
    native_missing: bool = False
    subsample: Optional[int] = None
    role: str = "simulated"
    source: str = ""
    license: str = ""
    citation: str = ""
    status: str = ""
    notes: str = ""
    prepare: Dict = field(default_factory=dict)

    @property
    def fmax(self):
        return self.masked_features[0]

    @property
    def path(self):
        p = Path(self.csv)
        return p if p.is_absolute() else REPO / p

    def non_feature_columns(self):
        cols = set(self.drop_columns) | set(self.id_columns) | {self.target}
        cols |= {c for c in (self.group_col, self.time_col) if c}
        return cols

    def feature_columns(self, df, exclude=()):
        """Features d'imputation : tout sauf cible, identifiants, colonnes retirées et `exclude`."""
        skip = self.non_feature_columns() | set(exclude)
        return [c for c in df.columns if c not in skip]

    def with_masked(self, cols):
        d = dict(self.__dict__)
        d["masked_features"] = list(cols)
        return DatasetSpec(**d)


def load_spec(name_or_path):
    p = Path(name_or_path)
    if not p.suffix:
        p = SPEC_DIR / f"{name_or_path}.json"
    with open(p, encoding="utf-8") as f:
        d = json.load(f)
    d = {k: v for k, v in d.items() if not k.startswith("_")}
    return DatasetSpec(**d)


def list_specs():
    return sorted(p.stem for p in SPEC_DIR.glob("*.json"))


def load_dataframe(spec, seed=42):
    """Lit le CSV préparé, retire drop_columns, sous-échantillonne si demandé (seed 42)."""
    import pandas as pd
    if not spec.path.exists():
        raise FileNotFoundError(
            f"{spec.path} introuvable : lancer scripts/paper2/download_datasets.py puis prepare_datasets.py")
    df = pd.read_csv(spec.path)
    df = df.drop(columns=[c for c in spec.drop_columns if c in df.columns])
    if spec.subsample and len(df) > spec.subsample:
        df = df.sample(n=spec.subsample, random_state=seed).reset_index(drop=True)
    for c in spec.masked_features:
        df[c] = df[c].astype(float)
    return df.reset_index(drop=True)
