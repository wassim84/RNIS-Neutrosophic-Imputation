"""D16 : chronomètre un essai complet par régresseur sur un dataset (seed 100, MCAR, taux donné)."""
import sys, time, warnings, json
warnings.filterwarnings("ignore")
from pathlib import Path
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
import pandas as pd
from rnis.revision.trial import run_trial
from rnis.revision.datasets import ORIGINAL
from rnis.revision.regressors import REGRESSORS

name = sys.argv[1]; rate = int(sys.argv[2]) if len(sys.argv) > 2 else 30
regs = sys.argv[3].split(",") if len(sys.argv) > 3 else REGRESSORS
d = ORIGINAL[name]
df = pd.read_csv(REPO / d["path"])
if d.get("sub"):
    df = df.sample(n=d["sub"], random_state=42).reset_index(drop=True)
out = []
for reg in regs:
    o = run_trial(df, d["target"], d["fmax"], rate, reg, 100, "MCAR", drop=d["drop"])
    o.insert(0, "dataset", name)
    out.append(o)
    print(reg, {k: round(float(v), 1) for k, v in o.iloc[0].items() if str(k).startswith("time_")}, flush=True)
res = pd.concat(out)
res.to_csv(REPO / f"results/v2/timing/trial_{name}_r{rate}.csv", index=False)
