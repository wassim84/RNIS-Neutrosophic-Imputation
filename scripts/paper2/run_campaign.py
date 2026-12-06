"""
Campagne du deuxième papier : datasets x mécanismes x taux x régresseurs x seeds.

Reprise automatique : chaque run terminé est ajouté à <out>/runs.jsonl (baselines : baselines.jsonl).
Relancer la même commande après une coupure saute les runs déjà faits.

Exemples
    # pilote (seeds de développement 1042-1043), un dataset, pour régler et chronométrer
    python scripts/paper2/run_campaign.py --phase pilot --datasets Ames --rates 30,70

    # campagne confirmatoire complète, 8 coeurs
    python scripts/paper2/run_campaign.py --phase confirm --nj 8

    # ablation GA-FS désactivée (P4), f_max seule
    python scripts/paper2/run_campaign.py --phase confirm --variant no_gafs --masked fmax

    # compter les runs et estimer la durée sans rien lancer
    python scripts/paper2/run_campaign.py --phase confirm --dry-run
"""
import argparse
import copy
import json
import os
import sys
import time
import warnings
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
# un thread BLAS par run : les runs sont déjà parallélisés (sinon MICE est x30 plus lent en campagne)
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402

from rnis.paper2.registry import load_dataframe, load_spec  # noqa: E402

ARRAYS = ("theta_star", "tif_per_group")


def set_dotted(cfg, key, value):
    d = cfg
    parts = key.split(".")
    for p in parts[:-1]:
        d = d.setdefault(p, {})
    d[parts[-1]] = value


def build_cfg(base, variant):
    cfg = copy.deepcopy(base)
    for k, v in base["variants"][variant].items():
        if not k.startswith("_"):
            set_dotted(cfg, k, v)
    return cfg


def _task(kind, name, cfg, mech, rate, reg, seed, masked):
    warnings.filterwarnings("ignore")
    t0 = time.time()
    spec = load_spec(name)
    if masked == "fmax":
        spec = spec.with_masked(spec.masked_features[:1])
    df = load_dataframe(spec, seed=42)
    try:
        if kind == "rnis":
            from rnis.paper2.protocol import run_level_multi
            rows = run_level_multi(df, spec, cfg, rate, mech, reg, seed)
        else:
            from rnis.paper2.baselines import run_baselines
            rows = run_baselines(df, spec, cfg, rate, mech, seed)
    except Exception as e:
        rows = [dict(dataset=name, mechanism=mech, missing_percent=rate, regressor=reg, seed=seed, error=repr(e)[:300])]
    dt = time.time() - t0
    for r in rows:
        r["run_time_s"] = dt
        if kind == "baseline":
            r.pop("regressor", None)
    return kind, (name, mech, rate, reg, seed), rows


def done_keys(path, kind):
    keys = set()
    if path.exists():
        for line in open(path, encoding="utf-8"):
            r = json.loads(line)
            if "error" not in r:
                keys.add((r["dataset"], r["mechanism"], r["missing_percent"], r.get("regressor") if kind == "rnis" else None, r["seed"]))
    return keys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(REPO / "configs" / "paper2" / "base.json"))
    ap.add_argument("--phase", choices=["pilot", "confirm"], default="pilot")
    ap.add_argument("--variant", default="main")
    ap.add_argument("--datasets", default=None, help="liste séparée par des virgules (défaut : base.json)")
    ap.add_argument("--mechanisms", default=None)
    ap.add_argument("--rates", default=None, help="10,30,70 ; couples asymétriques f_max:f_max2 : 10:20,20:10")
    ap.add_argument("--rate-design", default=None, choices=["diagonal", "asymmetric", "full_grid"],
                    help="diagonal = taux identiques ; asymmetric = couples de base.json ; full_grid = 7 x 7")
    ap.add_argument("--regressors", default=None)
    ap.add_argument("--masked", choices=["both", "fmax"], default=None)
    ap.add_argument("--nj", type=int, default=None)
    ap.add_argument("--no-baselines", action="store_true")
    ap.add_argument("--baselines-only", action="store_true")
    ap.add_argument("--out", default=None)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    base = json.load(open(a.config, encoding="utf-8"))
    cfg = build_cfg(base, a.variant)
    masked = a.masked or base["variants"][a.variant].get("_masked", "both")
    ds = a.datasets.split(",") if a.datasets else base["datasets"]
    mechs = a.mechanisms.split(",") if a.mechanisms else cfg["missingness"]["mechanisms"]
    mcfg = cfg["missingness"]
    if a.rates:
        rates = [x if ":" in x else int(x) for x in a.rates.split(",")]
    elif a.rate_design == "asymmetric":
        rates = [f"{p}:{q}" for p, q in mcfg["asymmetric_pairs"]]
    elif a.rate_design == "full_grid":
        rates = [f"{p}:{q}" for p in mcfg["rates"] for q in mcfg["rates"] if p != q]
    else:
        rates = mcfg["rates"]
    if masked == "fmax" and any(isinstance(r, str) for r in rates):
        raise SystemExit("Les couples de taux demandent deux features masquées (--masked both)")
    regs = a.regressors.split(",") if a.regressors else cfg["regressors"]
    seeds = cfg["seeds"][a.phase]
    nj = a.nj or int(os.environ.get("NJ", cfg["runtime"]["n_jobs"]))
    out = Path(a.out or REPO / "results" / "paper2" / a.phase / f"{a.variant}_{masked}")
    out.mkdir(parents=True, exist_ok=True)
    json.dump(dict(cfg=cfg, args=vars(a), masked=masked), open(out / "run_config.json", "w"), indent=2, ensure_ascii=False)

    files = {"rnis": out / "runs.jsonl", "baseline": out / "baselines.jsonl"}
    done = {k: done_keys(p, k) for k, p in files.items()}
    tasks = []
    for d in ds:
        for m in mechs:
            for r in rates:
                for s in seeds:
                    if not a.baselines_only:
                        tasks += [("rnis", d, m, r, g, s) for g in regs if (d, m, r, g, s) not in done["rnis"]]
                    if not a.no_baselines and (d, m, r, None, s) not in done["baseline"]:
                        tasks.append(("baseline", d, m, r, None, s))
    n_rnis = sum(t[0] == "rnis" for t in tasks)
    print(f"{len(tasks)} tâches à faire ({n_rnis} runs RNIS, {len(tasks) - n_rnis} baselines), "
          f"{sum(len(v) for v in done.values())} déjà faites ; sortie {out}")
    if a.dry_run:
        from estimate_runtime import estimate  # noqa
        estimate(tasks, masked, nj)
        return
    # les runs lents d'abord (MLP, SVR, CatBoost) : meilleur remplissage des coeurs
    slow = {"MLP": 0, "SVR": 1, "CatBoost": 2, "RandomForest": 3, "GradientBoosting": 4, "ExtraTrees": 5}
    tasks.sort(key=lambda t: slow.get(t[4], 9))
    fh = {k: open(p, "a", encoding="utf-8") for k, p in files.items()}
    t0, n = time.time(), 0
    gen = Parallel(n_jobs=nj, return_as="generator_unordered")(
        delayed(_task)(k, d, cfg, m, r, g, s, masked) for k, d, m, r, g, s in tasks)
    for kind, key, rows in gen:
        for row in rows:
            row = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in row.items() if k not in ARRAYS}
            fh[kind].write(json.dumps(row, default=float) + "\n")
        fh[kind].flush()
        n += 1
        if n % 50 == 0 or n == len(tasks):
            el = time.time() - t0
            print(f"  {n}/{len(tasks)}  {el / 3600:.2f} h écoulées, reste ~{el / n * (len(tasks) - n) / 3600:.2f} h", flush=True)
    for f in fh.values():
        f.close()


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    main()
