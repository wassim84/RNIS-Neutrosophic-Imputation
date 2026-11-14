#!/usr/bin/env python3
"""
Phase 2 bis — Correction neutrosophique ligne par ligne de toute la colonne f_max.

Summary:
- Chromosome continu 3K + n genes (n = lignes du dataset) : triplets (T, I, F) de groupe + une correction par ligne.
- La colonne est corrompue de facon controlee : valeurs manquantes (taux de missingness), bruitees et grossieres.
- Boucle sur les taux de missingness, les regresseurs (rowwise.regressors) et les seeds (rowwise.n_seeds).
- Sauvegarde rowwise_all_levels_summary.csv, sa version agregee (mean, std), les cellules corrigees
  et l'historique de fitness du premier seed. Les figures sont produites par rnis.plots.plot_rowwise.
"""

from rnis.paths import CONFIG_PATH, ROWWISE_DIR, resolve
import os
import sys
import json
import argparse
import warnings
warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from rnis.core.neutro_rowwise import run_level_rowwise, rowwise_cfg

ARRAY_KEYS = ("theta", "history", "cells")


def run_all_levels(cfg_path, original_csv=None, regressors=None, n_seeds_override=None):
    if isinstance(cfg_path, dict):
        cfg = cfg_path
    else:
        with open(cfg_path, "r", encoding="utf-8") as f:
            cfg = json.load(f)
    rw = rowwise_cfg(cfg)

    original_csv = original_csv or cfg.get("dataset_path")
    df_original = pd.read_csv(resolve(original_csv))

    m = cfg["missingness"]
    missing_levels = list(range(int(m["start"]), int(m["end"]) + 1, int(m["step"])))
    regressor_names = regressors or rw.get("regressors") or cfg.get("phase2_regressors", ["Ridge"])

    base_seed = int(cfg.get("seed", 42))
    n_seeds = int(n_seeds_override if n_seeds_override is not None else rw.get("n_seeds", cfg.get("n_seeds", 10)))
    seeds = [base_seed + k for k in range(n_seeds)]

    out_root = resolve(rw.get("outdir", str(ROWWISE_DIR)))
    out_root.mkdir(parents=True, exist_ok=True)

    print(f"[Row-wise] Dataset: {original_csv} ({len(df_original)} lignes)")
    print(f"[Row-wise] Taux de missingness: {missing_levels}")
    print(f"[Row-wise] Regresseurs: {regressor_names}")
    print(f"[Row-wise] Seeds: {seeds}")

    all_rows = []
    for level in missing_levels:
        for reg_name in regressor_names:
            print(f"\n--- {level}% | {reg_name} ({n_seeds} seeds) ---")

            def _eval_seed(s):
                try:
                    return run_level_rowwise(df_original, cfg, rate=level, regressor_name=reg_name, seed=s)
                except Exception as e:
                    print(f"ERROR at level {level}%, regressor {reg_name}, seed {s}: {e}")
                    import traceback
                    traceback.print_exc()
                    return None

            n_jobs = min(4, os.cpu_count() or 1)
            results = Parallel(n_jobs=n_jobs)(delayed(_eval_seed)(s) for s in seeds)

            for s, res in zip(seeds, results):
                if res is None:
                    continue
                if s == base_seed:
                    out_sub = out_root / f"missing_{level}" / reg_name
                    out_sub.mkdir(parents=True, exist_ok=True)
                    res["cells"].to_csv(out_sub / "rowwise_cells.csv", index=False)
                    pd.DataFrame({"cycle": np.arange(len(res["history"])), "fitness": res["history"]}).to_csv(
                        out_sub / "ga_history.csv", index=False)
                all_rows.append({k: v for k, v in res.items() if k not in ARRAY_KEYS})
                print(f"  [{level}% | {reg_name} | seed={s}] genes={res['n_genes']} | "
                      f"RMSE col naive={res['rmse_col_naive']:.4f}, zfix={res['rmse_col_zfix']:.4f}, "
                      f"neutro={res['rmse_col_neutro']:.4f} ({res['improvement_col_pct']:+.1f}%) | "
                      f"miss reg={res['rmse_miss_reg']:.4f}, neutro={res['rmse_miss_neutro']:.4f} | "
                      f"AUC={res['auc_detect_F']:.3f} | PICP={res['picp_miss']:.3f}")

            if all_rows:
                pd.DataFrame(all_rows).to_csv(out_root / "rowwise_all_levels_summary.csv", index=False)
                sys.stdout.flush()

    if not all_rows:
        print("No results to aggregate.")
        return None

    summary_df = pd.DataFrame(all_rows)
    summary_df.to_csv(out_root / "rowwise_all_levels_summary.csv", index=False)

    metric_cols = [c for c in summary_df.columns
                   if c not in ("missing_percent", "regressor", "seed") and pd.api.types.is_numeric_dtype(summary_df[c])]
    agg_df = summary_df.groupby(["missing_percent", "regressor"])[metric_cols].agg(["mean", "std"]).reset_index()
    agg_df.columns = [f"{c[0]}_{c[1]}" if c[1] else c[0] for c in agg_df.columns]
    agg_df.to_csv(out_root / "rowwise_all_levels_summary_aggregated.csv", index=False)
    print(f"\n[Summary] Resultats sauvegardes dans {out_root}")
    return summary_df


# ---------------- CLI ----------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Phase 2 bis - Correction neutrosophique row-wise de toute la colonne f_max")
    parser.add_argument("--config", default=str(CONFIG_PATH), help="Path to config.json")
    parser.add_argument("--original", default=None, help="Path to original complete dataset CSV")
    parser.add_argument("--regressors", nargs="+", default=None, help="Optional list of regressors to evaluate")
    parser.add_argument("--seeds", type=int, default=None, help="Override number of seeds")
    args = parser.parse_args()

    run_all_levels(args.config, args.original, regressors=args.regressors, n_seeds_override=args.seeds)
    print("\nPhase 2 row-wise complete!")
