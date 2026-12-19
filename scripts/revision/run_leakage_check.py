"""D5 : lance la vérification de fuite sur les 7 datasets d'origine et écrit results/v2/leakage_log.csv."""
import sys
from pathlib import Path
import pandas as pd
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
from rnis.revision.leakage import leakage_check
from rnis.revision.datasets import ORIGINAL

rows, summary = [], []
for name, d in ORIGINAL.items():
    df = pd.read_csv(REPO / d["path"])
    if d.get("sub"):
        df = df.sample(n=d["sub"], random_state=42).reset_index(drop=True)
    rec = dict(dataset=name, previously_dropped=";".join(sorted(d["drop"])))
    for ext in (False, True):
        kept, log = leakage_check(df, d["target"], d["fmax"], dataset=name, extended=ext)
        tag = "extended" if ext else "D5"
        for l in log:
            l["ruleset"] = tag
        rows += log
        found = sorted(l["column"] for l in log)
        rec[f"found_{tag}"] = ";".join(found)
        rec[f"identical_{tag}"] = sorted(d["drop"]) == found
    summary.append(rec)
out = REPO / "results/v2"
out.mkdir(parents=True, exist_ok=True)
pd.DataFrame(rows, columns=["ruleset", "dataset", "column", "rule", "partner", "explained", "value"]).to_csv(out / "leakage_log.csv", index=False)
s = pd.DataFrame(summary); s.to_csv(out / "leakage_check_original7.csv", index=False)
print(pd.DataFrame(rows).to_string()); print(s.to_string())
