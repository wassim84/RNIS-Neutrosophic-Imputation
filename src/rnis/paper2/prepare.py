"""
prepare.py
==========
Fichiers bruts (data/paper2/raw/<dataset>/) -> CSV numériques (data/paper2/<Nom>.csv).

Règles communes
  - aucune statistique apprise ici (pas de standardisation, pas d'imputation) : tout ce qui est
    appris se fait dans le protocole, sur le train seulement ;
  - les valeurs manquantes réelles restent NaN ;
  - les variables catégorielles nominales sont retirées ou codées en 0/1, les ordinales en entiers ;
  - les colonnes de fuite ne sont PAS supprimées ici mais listées dans drop_columns de la fiche,
    pour que la décision reste visible.
"""

from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[3]
RAW = REPO / "data" / "paper2" / "raw"
OUT = REPO / "data" / "paper2"


def _read_r(path, key=None):
    import pyreadr  # pip install pyreadr
    res = pyreadr.read_r(str(path))
    return res[key] if key else next(iter(res.values()))


# --------------------------------------------------------------------- santé
def parkinsons(raw):
    df = pd.read_csv(raw / "parkinsons_updrs.data")
    df = df.rename(columns={"subject#": "subject"})
    return df


def nhanes(raw):
    """Fusion par SEQN des fichiers XPT NHANES 2013-2014, adultes >= 20 ans, cible HbA1c (LBXGH).
    Les poids de sondage ne sont pas utilisés (limite à déclarer)."""
    keep = {
        "DEMO_H": ["SEQN", "RIDAGEYR", "RIAGENDR", "INDFMPIR"],
        "BMX_H": ["SEQN", "BMXWT", "BMXHT", "BMXBMI", "BMXWAIST"],
        "BPX_H": ["SEQN", "BPXSY1", "BPXDI1"],
        "GHB_H": ["SEQN", "LBXGH"],
        "GLU_H": ["SEQN", "LBXGLU"],          # glucose à jeun : sous-échantillon du matin (NA réels, MAR)
        "TCHOL_H": ["SEQN", "LBXTC"],
        "HDL_H": ["SEQN", "LBDHDD"],
        "TRIGLY_H": ["SEQN", "LBXTR"],        # à jeun aussi
        "BIOPRO_H": ["SEQN", "LBXSCR", "LBXSUA", "LBXSGL"],  # LBXSGL : glucose sérique, quasi doublon -> leakage.py
        "INS_H": ["SEQN", "LBXIN"],
    }
    df = None
    for name, cols in keep.items():
        f = raw / f"{name}.XPT"
        if not f.exists():
            f = raw / f"{name}.xpt"
        d = pd.read_sas(f, format="xport")[cols]
        df = d if df is None else df.merge(d, on="SEQN", how="left")
    df = df[(df["RIDAGEYR"] >= 20) & df["LBXGH"].notna()].copy()
    df["RIAGENDR"] = (df["RIAGENDR"] == 2).astype(float)  # 1 = femme
    return df.reset_index(drop=True)


# --------------------------------------------------------------------- sport
def body_performance(raw):
    df = pd.read_csv(raw / "bodyPerformance.csv")
    df["gender"] = (df["gender"] == "M").astype(float)
    df = df.drop(columns=["class"])  # classe A-D dérivée des tests : jamais une feature
    df.columns = [c.replace(" ", "_").replace("%", "pct") for c in df.columns]
    return df


def lahman(raw, min_year=1955, min_ab=100):
    """Table Batting (paquet CRAN Lahman ou CSV SABR). Une ligne = saison-joueur (stints agrégés).
    CS, SF, GIDP, IBB, SO non enregistrés certaines années : NA réels liés à l'époque (MAR)."""
    csv = raw / "Batting.csv"
    df = pd.read_csv(csv) if csv.exists() else _read_r(raw / "Batting.RData", "Batting")
    df = df.rename(columns={"2B": "X2B", "3B": "X3B"})
    num = ["G", "AB", "R", "H", "X2B", "X3B", "HR", "RBI", "SB", "CS", "BB", "SO", "IBB", "HBP", "SH", "SF", "GIDP"]
    # somme des stints : min_count=1 garde NA si la statistique n'est jamais enregistrée
    df = df.groupby(["playerID", "yearID"], as_index=False)[num].sum(min_count=1)
    df = df[(df["yearID"] >= min_year) & (df["AB"] >= min_ab)].reset_index(drop=True)
    df["player_code"] = pd.factorize(df["playerID"])[0]
    return df.drop(columns=["playerID"])


# --------------------------------------------------------------------- économie
def communities(raw):
    names = []
    for line in open(raw / "communities.names", encoding="latin-1"):
        if line.lower().startswith("@attribute"):
            names.append(line.split()[1])
    df = pd.read_csv(raw / "communities.data", header=None, names=names, na_values="?")
    # non prédictives selon la fiche UCI
    df = df.drop(columns=["county", "community", "communityname", "fold"])
    return df


_QUAL = {"Ex": 5, "Gd": 4, "TA": 3, "Fa": 2, "Po": 1}


def ames(raw):
    """Ames (De Cock, 2011), paquet CRAN AmesHousing (ames_raw) ou fichier AmesHousing.txt.
    Ordinales -> 0..5 (0 = équipement absent, ce n'est PAS une valeur manquante) ;
    Lot Frontage et Garage Yr Blt gardent leurs NA réels."""
    txt = raw / "AmesHousing.txt"
    df = pd.read_csv(txt, sep="\t") if txt.exists() else _read_r(raw / "ames_raw.rda")
    for c in ["Exter Qual", "Exter Cond", "Bsmt Qual", "Bsmt Cond", "Heating QC", "Kitchen Qual",
              "Fireplace Qu", "Garage Qual", "Garage Cond", "Pool QC"]:
        df[c] = df[c].map(_QUAL).fillna(0.0)
    df["Central Air"] = (df["Central Air"] == "Y").astype(float)
    df = df.drop(columns=["Order", "PID"])
    for c in df.columns:  # colonnes numériques lues comme texte selon la source
        if df[c].dtype == object:
            conv = pd.to_numeric(df[c], errors="coerce")
            if conv.notna().sum() >= df[c].notna().sum():
                df[c] = conv
    df = df.select_dtypes(include=[np.number])
    # absence de sous-sol : surfaces NA -> 0 (une seule maison)
    for c in ["BsmtFin SF 1", "BsmtFin SF 2", "Bsmt Unf SF", "Total Bsmt SF", "Bsmt Full Bath", "Bsmt Half Bath"]:
        df[c] = df[c].fillna(0.0)
    df.columns = [c.replace(" ", "_").replace("/", "_") for c in df.columns]
    return df


def fred_md(raw):
    """FRED-MD current.csv : 1re ligne = codes de transformation (McCracken et Ng, 2016).
    tcode 1 x ; 2 Δx ; 3 Δ²x ; 4 log x ; 5 Δlog x ; 6 Δ²log x ; 7 Δ(x_t/x_{t-1} - 1)."""
    df = pd.read_csv(raw / "current.csv")
    tcodes = df.iloc[0, 1:].astype(float)
    df = df.iloc[1:].dropna(how="all").copy()
    date = pd.to_datetime(df.iloc[:, 0], format="%m/%d/%Y")
    out = pd.DataFrame(index=df.index)
    for c, t in tcodes.items():
        x = df[c].astype(float)
        lx = np.log(x.where(x > 0))
        out[c] = {1: x, 2: x.diff(), 3: x.diff().diff(), 4: lx, 5: lx.diff(), 6: lx.diff().diff(),
                  7: (x / x.shift(1) - 1).diff()}[int(t)]
    out.insert(0, "t", (date.dt.year * 12 + date.dt.month - 1).to_numpy())
    out = out.iloc[2:]  # deux premières lignes perdues par les différences
    out.columns = [c.replace(" ", "_").replace("&", "and").replace(":", "_") for c in out.columns]
    return out.reset_index(drop=True)


# --------------------------------------------------------------------- bourse
def cnnpred(raw, index="SP"):
    """CNNpred, fichier Processed_<index>.csv. Cible = rendement du jour de l'indice (colonne mom),
    reconstruction contemporaine (pas de prévision). Close, Volume et EMA (niveaux) retirés."""
    df = pd.read_csv(raw / f"Processed_{index}.csv")
    date = pd.to_datetime(df.pop("Date"))
    df = df.drop(columns=["Name", "Close", "Volume"] + [c for c in df.columns if c.startswith("EMA_")])
    df = df.rename(columns={"mom": "ret"})
    df.insert(0, "t", (date - date.min()).dt.days.to_numpy())
    df = df.iloc[1:]  # 1re ligne : rendement non défini
    return df.reset_index(drop=True)


# --------------------------------------------------------------------- contrôle petit n
def diabetes(raw):
    from sklearn.datasets import load_diabetes
    d = load_diabetes(as_frame=True, scaled=False)
    df = d.frame.copy()
    df = df.rename(columns={"target": "progression"})
    return df


PREPARERS = {
    "Parkinsons": parkinsons, "NHANES": nhanes, "BodyPerformance": body_performance, "Lahman": lahman,
    "Communities": communities, "Ames": ames, "FRED_MD": fred_md, "CNNpred_SP": cnnpred,
    "Diabetes": diabetes,
}


def prepare(name, spec=None):
    raw = RAW / name
    kw = dict(spec.prepare) if spec is not None else {}
    df = PREPARERS[name](raw, **kw)
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{name}.csv"
    df.to_csv(path, index=False)
    return path, df
