"""D3–D4 : télécharge CTR23 + les six datasets ajoutés, applique la préparation et la vérification de fuite,
écrit results/v2/datasets_ctr23.csv, results/v2/datasets_d4.csv, complète leakage_log.csv et met les
datasets préparés en cache (data/v2/*.parquet)."""
import sys, warnings
warnings.filterwarnings("ignore")
from pathlib import Path
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
import pandas as pd
from rnis.revision import datasets as D

ext = "--extended" in sys.argv
out_dir = REPO / "data/v2"; out_dir.mkdir(parents=True, exist_ok=True)
res = REPO / "results/v2"
data, cards, logs = D.load_ctr23(extended_leakage=ext)
cols = ["dataset", "openml_id", "task_id", "n", "p", "f_max", "r", "excluded", "reason", "n_after", "p_after",
        "leakage_dropped", "dropped_categorical", "fmax_positive", "fmax_skew"]
cards[cols].to_csv(res / "datasets_ctr23.csv", index=False)
for name, d in data.items():
    d["df"].to_parquet(out_dir / f"ctr23_{name}.parquet")
rows = []
for name, fn in D.EXTRA_D4.items():
    d = fn()
    out, card, log = D.prepare(d["df"], d["target"], fmax=d["fmax"], name=name, extended_leakage=ext)
    rows.append(card); logs += log
    if out is not None:
        out.to_parquet(out_dir / f"d4_{name}.parquet")
pd.DataFrame(rows).to_csv(res / "datasets_d4.csv", index=False)
lg = pd.DataFrame(logs); lg.insert(0, "ruleset", "extended" if ext else "D5")
old = pd.read_csv(res / "leakage_log.csv")
old = old[old.dataset.isin(D.ORIGINAL.keys())]
pd.concat([old, lg]).to_csv(res / "leakage_log.csv", index=False)
print(cards[["dataset", "n", "p", "f_max", "r", "excluded", "reason", "leakage_dropped", "fmax_positive"]].to_string())
print(pd.DataFrame(rows)[["dataset", "n", "p", "f_max", "r", "excluded", "reason", "leakage_dropped", "fmax_positive"]].to_string())
