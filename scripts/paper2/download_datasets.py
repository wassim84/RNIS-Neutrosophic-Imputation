"""
Télécharge les fichiers bruts des datasets du deuxième papier dans data/paper2/raw/<Nom>/.

À lancer sur votre PC (les serveurs UCI, CDC et St. Louis Fed ne sont pas joignables depuis
l'environnement où ce script a été écrit). Pour chaque fichier, les URL sont essayées dans l'ordre :
source officielle d'abord, miroir GitHub ensuite. Les fichiers déjà présents ne sont pas retéléchargés.

Usage :
    python scripts/paper2/download_datasets.py            # tous
    python scripts/paper2/download_datasets.py Parkinsons Ames
"""
import io
import sys
import urllib.request
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
RAW = REPO / "data" / "paper2" / "raw"
UCI = "https://archive.ics.uci.edu/static/public"
NH = "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2013/DataFiles"
NH_OLD = "https://wwwn.cdc.gov/Nchs/Nhanes/2013-2014"
GH = "https://raw.githubusercontent.com"

# nom -> liste de (fichier attendu, [urls], membre à extraire si l'URL est un zip)
SOURCES = {
    "Parkinsons": [("parkinsons_updrs.data",
                    [f"{UCI}/189/parkinsons+telemonitoring.zip"], "parkinsons_updrs.data")],
    "NHANES": [(f"{f}.XPT", [f"{NH}/{f}.xpt", f"{NH_OLD}/{f}.XPT"], None)
               for f in ["DEMO_H", "BMX_H", "BPX_H", "GHB_H", "GLU_H", "TCHOL_H", "HDL_H", "TRIGLY_H",
                         "BIOPRO_H", "INS_H"]],
    # Licence du miroir Kaggle non confirmée : vérifier, ou retélécharger depuis data.go.kr
    "BodyPerformance": [("bodyPerformance.csv",
                         [f"{GH}/keren31/colab/main/bodyPerformance.csv"], None)],
    # Paquet CRAN Lahman (dépôt officiel cdalzell/Lahman) ; ou déposer Batting.csv de sabr.org
    "Lahman": [("Batting.RData", [f"{GH}/cdalzell/Lahman/master/data/Batting.RData"], None)],
    "Communities": [("communities.data", [f"{UCI}/183/communities+and+crime.zip"], "communities.data"),
                    ("communities.names", [f"{UCI}/183/communities+and+crime.zip"], "communities.names")],
    # Paquet CRAN AmesHousing (dépôt officiel topepo/AmesHousing), données brutes de De Cock
    "Ames": [("ames_raw.rda", [f"{GH}/topepo/AmesHousing/master/data/ames_raw.rda"], None)],
    "FRED_MD": [("current.csv",
                 ["https://www.stlouisfed.org/-/media/project/frbstl/stlouisfed/research/fred-md/monthly/current.csv",
                  "https://files.stlouisfed.org/files/htdocs/fred-md/monthly/current.csv"], None)],
    # Dépôt des auteurs (Hoseinzade et Haratizadeh) ; même contenu que UCI 554
    "CNNpred_SP": [(f"Processed_{i}.csv",
                    [f"{GH}/hoseinzadeehsan/CNNpred-Keras/master/Dataset/Processed_{i}.csv"], None)
                   for i in ["SP", "DJI", "NASDAQ", "NYA", "RUT"]],
    "Diabetes": [],  # fourni par scikit-learn
}


def fetch(url):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (research download script)"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.read()


def download(name):
    d = RAW / name
    d.mkdir(parents=True, exist_ok=True)
    ok = True
    for fname, urls, member in SOURCES[name]:
        dest = d / fname
        if dest.exists() and dest.stat().st_size > 0:
            print(f"  = {name}/{fname} déjà présent")
            continue
        for url in urls:
            try:
                data = fetch(url)
                if member:
                    with zipfile.ZipFile(io.BytesIO(data)) as z:
                        m = next(n for n in z.namelist() if n.endswith(member))
                        data = z.read(m)
                if data[:40].startswith(b"version https://git-lfs"):
                    raise ValueError("pointeur Git LFS, pas les données")
                dest.write_bytes(data)
                print(f"  + {name}/{fname} ({len(data) / 1e6:.1f} Mo) depuis {url}")
                break
            except Exception as e:
                print(f"  ! {url} : {e}")
        else:
            ok = False
            print(f"  x {name}/{fname} : échec, à déposer à la main dans {d}")
    return ok


if __name__ == "__main__":
    names = sys.argv[1:] or list(SOURCES)
    bad = [n for n in names if not download(n)]
    print("Terminé." if not bad else f"Échecs : {bad}")
