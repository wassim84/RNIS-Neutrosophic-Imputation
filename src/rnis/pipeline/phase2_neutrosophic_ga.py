#!/usr/bin/env python3
"""
Phase 2 — Neutrosophic GA-based imputation & target optimization (Protocole strict sans fuite de donnees)

Summary:
- Chromosome continu 3K genes reels dans [0, 1] (un triplet T, I, F par groupe de quantiles).
- Boucle sur tous les taux de missingness (10%, 20%, ..., 70%).
- Evalue l'imputation strictement out-of-sample sur les lignes manquantes du test.
- Calibre sur la validation interne V du train.
- Effectue l'analyse de sensibilite a K sur V1 / V2 (k_sensitivity.csv).
- Sauvegarde ga_all_levels_summary.csv et genere les visualisations requises.
"""

from rnis.paths import COMPARE_DIR, CONFIG_PATH, PLOTS_DIR
import os
import sys
import json
import warnings
warnings.filterwarnings("ignore")
from pathlib import Path
import argparse
import time
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from rnis.core.db_utils import DatabaseHandler
from rnis.core.neutro_protocol import (
    run_level,
    run_k_sensitivity,
    decode,
    neutro_bounds,
    ALPHA,
    BETA,
    GAMMA
)


def rmse(y_true, y_pred):
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def evaluate_metrics(y_true, y_pred):
    return {
        "rmse": rmse(y_true, y_pred),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred))
    }


# ---------------- Main GA Process per Run ----------------

def run_neutrosophic_ga(cfg_path, original_csv=None, regressor_name="Ridge", outdir=None, missing_percent=None, seed=42):
    """
    Execute la Phase 2 selon le protocole strict sans fuite de donnees via neutro_protocol.run_level.
    """
    if isinstance(cfg_path, dict):
        cfg = cfg_path
    else:
        with open(cfg_path, "r", encoding="utf-8") as f:
            cfg = json.load(f)

    if original_csv is None:
        original_csv = cfg.get("dataset_path", "data/Life_Style_Data_numeric.csv")

    df_original = pd.read_csv(original_csv)
    rate = missing_percent if missing_percent is not None else 10

    # Appel du protocole sans fuite
    res = run_level(df_original, cfg, rate=rate, regressor_name=regressor_name, seed=seed)

    out_root = Path(outdir or cfg.get("outdir", str(COMPARE_DIR)))
    if f"missing_{rate}" in str(out_root):
        out_sub = out_root / regressor_name
    else:
        out_sub = out_root / f"missing_{rate}" / regressor_name
    out_sub.mkdir(parents=True, exist_ok=True)

    tif_matrix = res["tif_per_group"]
    K = res["K"]

    row_data = {
        "missing_percent": res["missing_percent"],
        "regressor": regressor_name,
        "seed": seed,
        "K": K,
        "baseline_rmse": res["baseline_rmse"],
        "baseline_mae": res["baseline_mae"],
        "baseline_r2": res["baseline_r2"],
        "neutro_rmse": res["neutro_rmse"],
        "neutro_mae": res["neutro_mae"],
        "neutro_r2": res["neutro_r2"],
        "improvement_rmse": res["improvement_rmse"],
        "improvement_pct": res["improvement_pct"],
        "rmse_imp_reg": res["rmse_imp_reg"],
        "mae_imp_reg": res["mae_imp_reg"],
        "r2_imp_reg": res["r2_imp_reg"],
        "rmse_imp_scalar": res["rmse_imp_scalar"],
        "mae_imp_scalar": res["mae_imp_scalar"],
        "r2_imp_scalar": res["r2_imp_scalar"],
        "rmse_imp_neutro": res["rmse_imp_neutro"],
        "mae_imp_neutro": res["mae_imp_neutro"],
        "r2_imp_neutro": res["r2_imp_neutro"],
        "picp_neutro": res["picp_neutro"],
        "mpiw_neutro": res["mpiw_neutro"],
        **{k: res[k] for k in ("wis_neutro", "picp_conf", "mpiw_conf", "wis_conf", "picp_confg", "mpiw_confg", "wis_confg")},
        "shift_mean": float(np.mean(res["shift_per_group"])),
        "I_mean": float(np.mean(tif_matrix[:, 1])),
        "rmse_target_base": res["rmse_target_base"],
        "rmse_target_neutro": res["rmse_target_neutro"],
        "improvement_target_rmse": res["improvement_target_rmse"],
        "improvement_target_pct": res["improvement_target_pct"],
    }

    # Sauvegarde des metriques individuelles
    summary_df = pd.DataFrame([row_data])
    summary_df.to_csv(out_sub / "summary_run.csv", index=False)

    # Sauvegarde des triplets optimaux par groupe
    df_triplets = pd.DataFrame({
        "group": np.arange(K),
        "T": tif_matrix[:, 0],
        "I": tif_matrix[:, 1],
        "F": tif_matrix[:, 2],
        "shift": res["shift_per_group"],
        "n_test_missing": res["n_per_group"],
        "scalar_c_k": res["c_k"]
    })
    df_triplets.to_csv(out_sub / "best_tif_groups.csv", index=False)

    # Sauvegarde MySQL securisee (optionnelle)
    try:
        db = DatabaseHandler(cfg_path if isinstance(cfg_path, (str, Path)) else str(CONFIG_PATH))
        if db.connect():
            db.create_tables()
            db.insert_ga_summary(
                miss_pct=res["missing_percent"],
                regressor=regressor_name,
                base_rmse=res["baseline_rmse"],
                neutro_rmse=res["neutro_rmse"],
                imp_pct=res["improvement_pct"],
                alpha=ALPHA, beta=BETA, gamma=GAMMA,
                gens=int(cfg.get("ga", {}).get("generations", 50)),
                sample=len(df_original), time_s=0.0
            )
            db.insert_imputation_result(
                miss_pct=res["missing_percent"],
                imp_type="NeutrosophicGA",
                imp_name="NeutrosophicGA",
                target_model=regressor_name,
                rmse=res["neutro_rmse"],
                mae=res["neutro_mae"],
                r2=res["neutro_r2"]
            )
            db.close()
    except Exception:
        pass

    return res


# ---------------- Visualizations ----------------

def plot_shift_and_uncertainty_by_group(group_records, out_root):
    """
    Figure du shift (alpha*T - gamma*F) et de I par groupe, avec un panneau par taux (Etape 7).
    """
    import matplotlib.pyplot as plt

    if not group_records:
        return

    df_grp = pd.DataFrame(group_records)
    missing_levels = sorted(df_grp["missing_percent"].unique())
    n_levels = len(missing_levels)
    if n_levels == 0:
        return

    fig, axes = plt.subplots(1, n_levels, figsize=(3.8 * n_levels, 4.5), sharey=True)
    if n_levels == 1:
        axes = [axes]

    for ax, lvl in zip(axes, missing_levels):
        sub = df_grp[df_grp["missing_percent"] == lvl].groupby("group").mean(numeric_only=True).reset_index()
        groups = sub["group"].values
        shifts = sub["shift"].values
        indets = sub["I"].values

        x = np.arange(len(groups))
        width = 0.35

        ax.bar(x - width/2, shifts, width, label="Shift (αT - γF)", color="royalblue", alpha=0.85)
        ax.bar(x + width/2, indets, width, label="Indeterminacy (I)", color="coral", alpha=0.85)

        ax.set_title(f"Missing {lvl}%", fontsize=11, fontweight="bold")
        ax.set_xlabel("Group (quantile)", fontsize=10)
        ax.set_xticks(x)
        ax.set_xticklabels([f"G{g}" for g in groups])
        ax.axhline(0, color="gray", linestyle="--", linewidth=0.8)
        ax.grid(True, alpha=0.3, axis="y")

    axes[0].set_ylabel("Value", fontsize=11)
    axes[0].legend(fontsize=9, loc="upper left")
    plt.suptitle("Center Shift and Indeterminacy (I) by Group and Missing Rate", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()

    out_root = Path(out_root)
    fig_path1 = out_root / "shift_uncertainty_by_group.png"
    plt.savefig(fig_path1, dpi=150, bbox_inches="tight")

    plots_dir = PLOTS_DIR
    plots_dir.mkdir(parents=True, exist_ok=True)
    fig_path2 = plots_dir / "shift_uncertainty_by_group.png"
    plt.savefig(fig_path2, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[Plot] Figure shift & indeterminacy sauvegardee : {fig_path1}")


def generate_comparison_plots(summary_df, out_root):
    """
    Genere les traces comparatifs agreges sur les seeds.
    """
    import matplotlib.pyplot as plt
    out_root = Path(out_root)
    plots_dir = PLOTS_DIR
    plots_dir.mkdir(parents=True, exist_ok=True)

    if "seed" in summary_df.columns:
        mean_df = summary_df.groupby(["missing_percent", "regressor"], as_index=False).mean(numeric_only=True)
    else:
        mean_df = summary_df.copy()

    best_per_level = mean_df.loc[mean_df.groupby("missing_percent")["neutro_rmse"].idxmin()]
    x = best_per_level["missing_percent"].values

    # Plot 1: RMSE Comparison (Best Regressor)
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(x, best_per_level["baseline_rmse"], marker='o', linewidth=2, label="Baseline (Best Regressor)", color='blue', linestyle='--')
    ax.plot(x, best_per_level["neutro_rmse"], marker='s', linewidth=2, label="Neutrosophic GA (Best Regressor)", color='red')

    for _, row in best_per_level.iterrows():
        ax.annotate(str(row['regressor']),
                    (row['missing_percent'], row['neutro_rmse']),
                    textcoords="offset points", xytext=(0, 10), ha='center', fontsize=8, rotation=45)

    ax.fill_between(x, best_per_level["baseline_rmse"], best_per_level["neutro_rmse"],
                    where=best_per_level["neutro_rmse"] < best_per_level["baseline_rmse"],
                    alpha=0.3, color='green', label='Improvement')
    ax.set_xlabel("Missingness (%)", fontsize=12)
    ax.set_ylabel("RMSE", fontsize=12)
    ax.set_title("Best RMSE Achieved: Baseline vs Neutrosophic GA", fontsize=14)
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_root / "rmse_comparison_best_regressors.png", dpi=150)
    plt.savefig(plots_dir / "rmse_comparison_best_regressors.png", dpi=150)
    plt.close()

    # Plot 2: Improvement %
    fig, ax = plt.subplots(figsize=(12, 6))
    colors = ['green' if v > 0 else 'red' for v in best_per_level["improvement_pct"]]
    bars = ax.bar(x, best_per_level["improvement_pct"], color=colors, width=5, alpha=0.7)
    ax.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
    ax.set_xlabel("Missingness (%)", fontsize=12)
    ax.set_ylabel("RMSE Improvement (%)", fontsize=12)
    ax.set_title("RMSE Improvement Impact by Neutrosophic GA (Best Regressor)", fontsize=14)
    ax.grid(True, alpha=0.3, axis='y')

    for bar, val in zip(bars, best_per_level["improvement_pct"]):
        ypos = bar.get_height() + (0.5 if val >= 0 else -1.5)
        ax.text(bar.get_x() + bar.get_width()/2, ypos, f'{val:+.1f}%',
                ha='center', va='bottom' if val >= 0 else 'top', fontsize=9)

    plt.tight_layout()
    plt.savefig(out_root / "improvement_pct_best.png", dpi=150)
    plt.savefig(plots_dir / "improvement_pct_best.png", dpi=150)
    plt.close()


# ---------------- Run All Missingness Levels ----------------

def run_all_levels(cfg_path, original_csv=None, phase1_dir=None, regressors=None, n_seeds_override=None):
    """
    Boucle sur les taux de missingness (10%..70%), les regresseurs et les seeds.
    Genere ga_all_levels_summary.csv et k_sensitivity.csv.
    """
    if isinstance(cfg_path, dict):
        cfg = cfg_path
    else:
        with open(cfg_path, "r", encoding="utf-8") as f:
            cfg = json.load(f)

    if original_csv is None:
        original_csv = cfg.get("dataset_path", "data/Life_Style_Data_numeric.csv")

    df_original = pd.read_csv(original_csv)

    missing_cfg = cfg["missingness"]
    start = int(missing_cfg["start"])
    end = int(missing_cfg["end"])
    step = int(missing_cfg["step"])
    missing_levels = list(range(start, end + 1, step))

    if regressors is not None and len(regressors) > 0:
        regressor_names = regressors
    elif "phase2_regressors" in cfg:
        regressor_names = cfg["phase2_regressors"]
    else:
        regressor_names = cfg.get("regressors", ["Ridge"])

    out_root = Path(cfg.get("outdir", str(COMPARE_DIR)))
    out_root.mkdir(parents=True, exist_ok=True)

    base_seed = int(cfg.get("seed", 42))
    n_seeds = int(n_seeds_override if n_seeds_override is not None else cfg.get("n_seeds", 10))
    seeds = [base_seed + k for k in range(n_seeds)]

    print(f"[Phase 2 GA] Taux de missingness: {missing_levels}")
    print(f"[Phase 2 GA] Regresseurs: {regressor_names}")
    print(f"[Phase 2 GA] Seeds: {seeds}")

    all_rows = []
    group_records = []
    k_sens_rows = []

    # 1. Analyse de sensibilite a K sur V1 / V2 (Etape 6)
    print(f"\n{'='*80}")
    print(f"Etape 6: Analyse de sensibilite a K (k_sensitivity.csv sur {len(missing_levels)} taux x {n_seeds} seeds)")
    print(f"{'='*80}")
    k_eval_reg = regressor_names[0]

    def _eval_k_sens(lvl, s):
        try:
            return run_k_sensitivity(df_original, cfg, rate=lvl, regressor_name=k_eval_reg, seed=s)
        except Exception as e:
            print(f"Warning: k_sensitivity error level {lvl}%, seed {s}: {e}")
            return []

    sens_tasks = [(lvl, s) for lvl in missing_levels for s in seeds]
    n_jobs = min(4, os.cpu_count() or 1)
    sens_results = Parallel(n_jobs=n_jobs)(delayed(_eval_k_sens)(lvl, s) for lvl, s in sens_tasks)
    for res_list in sens_results:
        k_sens_rows.extend(res_list)

    k_sens_df = pd.DataFrame(k_sens_rows)
    k_sens_path = out_root / "k_sensitivity.csv"
    k_sens_df.to_csv(k_sens_path, index=False)
    print(f"[K-Sensitivity] Sauvegarde dans {k_sens_path} ({len(k_sens_df)} lignes)")

    # 2. Evaluation de tous les niveaux et regresseurs
    for level in missing_levels:
        print(f"\n{'='*80}")
        print(f"Processing Missingness Level: {level}%")
        print(f"{'='*80}")

        for reg_name in regressor_names:
            print(f"\n--- Running GA with Regressor: {reg_name} ({n_seeds} seeds) ---")
            level_out_dir = out_root / f"missing_{level}"

            def _eval_seed(s):
                try:
                    return run_neutrosophic_ga(
                        cfg_path=cfg,
                        original_csv=original_csv,
                        regressor_name=reg_name,
                        outdir=str(level_out_dir),
                        missing_percent=level,
                        seed=s
                    )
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
                tif_mat = res["tif_per_group"]
                K_val = res["K"]
                row = {
                    "missing_percent": level,
                    "regressor": reg_name,
                    "seed": s,
                    "K": K_val,
                    "baseline_rmse": res["baseline_rmse"],
                    "baseline_mae": res["baseline_mae"],
                    "baseline_r2": res["baseline_r2"],
                    "neutro_rmse": res["neutro_rmse"],
                    "neutro_mae": res["neutro_mae"],
                    "neutro_r2": res["neutro_r2"],
                    "improvement_rmse": res["improvement_rmse"],
                    "improvement_pct": res["improvement_pct"],
                    "rmse_imp_reg": res["rmse_imp_reg"],
                    "mae_imp_reg": res["mae_imp_reg"],
                    "r2_imp_reg": res["r2_imp_reg"],
                    "rmse_imp_scalar": res["rmse_imp_scalar"],
                    "mae_imp_scalar": res["mae_imp_scalar"],
                    "r2_imp_scalar": res["r2_imp_scalar"],
                    "rmse_imp_neutro": res["rmse_imp_neutro"],
                    "mae_imp_neutro": res["mae_imp_neutro"],
                    "r2_imp_neutro": res["r2_imp_neutro"],
                    "picp_neutro": res["picp_neutro"],
                    "mpiw_neutro": res["mpiw_neutro"],
        **{k: res[k] for k in ("wis_neutro", "picp_conf", "mpiw_conf", "wis_conf", "picp_confg", "mpiw_confg", "wis_confg")},
                    "shift_mean": float(np.mean(res["shift_per_group"])),
                    "I_mean": float(np.mean(tif_mat[:, 1])),
                    "rmse_target_base": res["rmse_target_base"],
                    "rmse_target_neutro": res["rmse_target_neutro"],
                    "improvement_target_rmse": res["improvement_target_rmse"],
                    "improvement_target_pct": res["improvement_target_pct"],
                }
                all_rows.append(row)

                # Enregistrement pour le trace Etape 7
                for g in range(K_val):
                    group_records.append({
                        "missing_percent": level,
                        "regressor": reg_name,
                        "seed": s,
                        "group": g,
                        "shift": float(res["shift_per_group"][g]),
                        "I": float(tif_mat[g, 1]),
                        "T": float(tif_mat[g, 0]),
                        "F": float(tif_mat[g, 2]),
                    })

                print(f"  [{level}% | {reg_name} | seed={s}] RMSE reg={res['rmse_imp_reg']:.4f}, scalar={res['rmse_imp_scalar']:.4f}, neutro={res['rmse_imp_neutro']:.4f} (gain={res['improvement_pct']:+.2f}%) | PICP={res['picp_neutro']:.4f} | MPIW={res['mpiw_neutro']:.4f}")

            # Sauvegarde progressive
            if all_rows:
                curr_df = pd.DataFrame(all_rows)
                curr_df.to_csv(out_root / "ga_all_levels_summary.csv", index=False)
                sys.stdout.flush()

    if not all_rows:
        print("No results to aggregate.")
        return None

    summary_df = pd.DataFrame(all_rows)
    summary_csv = out_root / "ga_all_levels_summary.csv"
    summary_df.to_csv(summary_csv, index=False)
    print(f"\n[Summary] Detailed summary sauvegarde dans {summary_csv}")

    metric_cols = [
        "baseline_rmse", "baseline_mae", "baseline_r2",
        "neutro_rmse", "neutro_mae", "neutro_r2",
        "improvement_rmse", "improvement_pct",
        "rmse_imp_reg", "mae_imp_reg", "r2_imp_reg",
        "rmse_imp_scalar", "mae_imp_scalar", "r2_imp_scalar",
        "rmse_imp_neutro", "mae_imp_neutro", "r2_imp_neutro",
        "picp_neutro", "mpiw_neutro", "wis_neutro",
        "picp_conf", "mpiw_conf", "wis_conf", "picp_confg", "mpiw_confg", "wis_confg",
        "shift_mean", "I_mean",
        "rmse_target_base", "rmse_target_neutro",
        "improvement_target_rmse", "improvement_target_pct"
    ]
    agg_df = summary_df.groupby(["missing_percent", "regressor"])[metric_cols].agg(["mean", "std"]).reset_index()
    agg_df.columns = [f"{c[0]}_{c[1]}" if c[1] else c[0] for c in agg_df.columns]
    agg_csv = out_root / "ga_all_levels_summary_aggregated.csv"
    agg_df.to_csv(agg_csv, index=False)
    print(f"[Summary] Aggregated summary (mean & std) sauvegarde dans {agg_csv}")

    # Visualisations
    generate_comparison_plots(summary_df, out_root)
    plot_shift_and_uncertainty_by_group(group_records, out_root)

    return summary_df


# ---------------- CLI ----------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Phase2 Neutrosophic GA - Run all missingness levels")
    parser.add_argument("--config", default=str(CONFIG_PATH), help="Path to config.json")
    parser.add_argument("--original", default=None, help="Path to original complete dataset CSV")
    parser.add_argument("--phase1_dir", default=None, help="Directory containing Phase 1 results")
    parser.add_argument("--regressors", nargs="+", default=None, help="Optional list of regressors to evaluate")
    parser.add_argument("--seeds", type=int, default=None, help="Override number of seeds")
    args = parser.parse_args()

    if args.original is None:
        with open(args.config, "r", encoding="utf-8") as f:
            cfg = json.load(f)
        args.original = cfg.get("dataset_path", "data/Life_Style_Data_numeric.csv")

    summary = run_all_levels(args.config, args.original, args.phase1_dir, regressors=args.regressors, n_seeds_override=args.seeds)
    print("\nPhase 2 GA complete!")
