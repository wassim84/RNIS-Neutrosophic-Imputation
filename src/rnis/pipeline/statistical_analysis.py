#!/usr/bin/env python3
"""
statistical_analysis.py
=======================
Analyse statistique rigoureuse des résultats de Phase 2 :
- Comparaison out-of-sample : Régression seule vs Calibration scalaire vs Correction neutrosophique GA
- Test de Wilcoxon apparié sur les 10 seeds pour chaque niveau de masquage (10% à 70%)
- Métriques d'imputation (RMSE, MAE, R², PICP, MPIW) et métriques avales (Calories_Burned en kcal)
- Rapport en français sans compromis : les gains/pertes sont rapportés exactement tels qu'obtenus.
"""

from rnis.paths import COMPARE_DIR
import sys
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.stats import wilcoxon


def run_statistical_analysis(csv_path=str(COMPARE_DIR / "ga_all_levels_summary.csv")):
    path = Path(csv_path)
    if not path.exists():
        print(f"Erreur: Le fichier {csv_path} n'existe pas encore.")
        return None

    df = pd.read_csv(path)
    print(f"Dataset chargé : {len(df)} lignes depuis {csv_path}")
    print(f"Colonnes disponibles : {list(df.columns)}")

    levels = sorted(df["missing_percent"].unique())
    regressors = sorted(df["regressor"].unique())
    n_seeds = len(df["seed"].unique()) if "seed" in df.columns else 1

    print(f"\nNiveaux de masquage : {levels}")
    print(f"Régresseurs ({len(regressors)}) : {regressors}")
    print(f"Nombre de seeds : {n_seeds}")

    # -------------------------------------------------------------------------
    # 1. Analyse globale par taux (moyennée sur les régresseurs ou meilleur régresseur)
    # -------------------------------------------------------------------------
    results_table = []

    print("\n" + "=" * 90)
    print("BILAN STATISTIQUE PAR TAUX DE MASQUAGE (10 SEEDS APPARIÉES)")
    print("=" * 90)

    for lvl in levels:
        sub = df[df["missing_percent"] == lvl]

        # Si multi-régresseurs, nous pouvons analyser :
        # A) Soit sur le meilleur régresseur (le plus compétitif)
        # B) Soit globalement sur l'ensemble des runs (appariés par seed/regresseur)
        
        # Identification du meilleur régresseur sur ce niveau (min mean rmse_imp_reg)
        reg_means = sub.groupby("regressor")["rmse_imp_reg"].mean()
        best_reg = reg_means.idxmin()

        sub_best = sub[sub["regressor"] == best_reg]

        reg_vals = sub_best["rmse_imp_reg"].values
        scal_vals = sub_best["rmse_imp_scalar"].values
        neut_vals = sub_best["rmse_imp_neutro"].values

        # Wilcoxon neutro vs reg
        diff_reg = neut_vals - reg_vals
        if np.all(diff_reg == 0):
            stat_reg, p_reg = 0.0, 1.0
        else:
            try:
                res_w_reg = wilcoxon(neut_vals, reg_vals, zero_method='wilcox')
                stat_reg, p_reg = float(res_w_reg.statistic), float(res_w_reg.pvalue)
            except Exception as e:
                stat_reg, p_reg = np.nan, np.nan

        # Wilcoxon neutro vs scalar
        diff_scal = neut_vals - scal_vals
        if np.all(diff_scal == 0):
            stat_scal, p_scal = 0.0, 1.0
        else:
            try:
                res_w_scal = wilcoxon(neut_vals, scal_vals, zero_method='wilcox')
                stat_scal, p_scal = float(res_w_scal.statistic), float(res_w_scal.pvalue)
            except Exception as e:
                stat_scal, p_scal = np.nan, np.nan

        gain_vs_reg_pct = (reg_vals.mean() - neut_vals.mean()) / reg_vals.mean() * 100.0
        gain_vs_scal_pct = (scal_vals.mean() - neut_vals.mean()) / scal_vals.mean() * 100.0

        picp_mean = sub_best["picp_neutro"].mean() if "picp_neutro" in sub_best.columns else np.nan
        mpiw_mean = sub_best["mpiw_neutro"].mean() if "mpiw_neutro" in sub_best.columns else np.nan

        results_table.append({
            "Taux (%)": lvl,
            "Meilleur Régresseur": best_reg,
            "RMSE Reg (mean ± std)": f"{reg_vals.mean():.4f} ± {reg_vals.std():.4f}",
            "RMSE Scal (mean ± std)": f"{scal_vals.mean():.4f} ± {scal_vals.std():.4f}",
            "RMSE Neutro (mean ± std)": f"{neut_vals.mean():.4f} ± {neut_vals.std():.4f}",
            "Gain vs Reg (%)": f"{gain_vs_reg_pct:+.2f}%",
            "Wilcoxon vs Reg (p-val)": f"p={p_reg:.4f}" if not np.isnan(p_reg) else "N/A",
            "Gain vs Scal (%)": f"{gain_vs_scal_pct:+.2f}%",
            "Wilcoxon vs Scal (p-val)": f"p={p_scal:.4f}" if not np.isnan(p_scal) else "N/A",
            "PICP (mean)": f"{picp_mean:.3f}",
            "MPIW (mean)": f"{mpiw_mean:.4f}"
        })

    summary_table_df = pd.DataFrame(results_table)
    print(summary_table_df.to_string(index=False))

    # -------------------------------------------------------------------------
    # 2. Analyse avale (Calories_Burned en kcal) pour le meilleur régresseur
    # -------------------------------------------------------------------------
    target_table = []
    for lvl in levels:
        sub = df[df["missing_percent"] == lvl]
        best_reg = sub.groupby("regressor")["rmse_imp_reg"].mean().idxmin()
        sub_best = sub[sub["regressor"] == best_reg]
        tb_vals = sub_best["rmse_target_base"].values
        tn_vals = sub_best["rmse_target_neutro"].values
        
        diff = tn_vals - tb_vals
        if np.all(diff == 0):
            stat, p_val = 0.0, 1.0
        else:
            try:
                res_w = wilcoxon(tn_vals, tb_vals, zero_method='wilcox')
                stat, p_val = float(res_w.statistic), float(res_w.pvalue)
            except Exception:
                stat, p_val = np.nan, np.nan
        gain_pct = (tb_vals.mean() - tn_vals.mean()) / tb_vals.mean() * 100.0
        target_table.append({
            "Taux (%)": lvl,
            "Régresseur": best_reg,
            "Cible Base (kcal)": f"{tb_vals.mean():.4f} ± {tb_vals.std():.4f}",
            "Cible Neutro (kcal)": f"{tn_vals.mean():.4f} ± {tn_vals.std():.4f}",
            "Gain Cible (%)": f"{gain_pct:+.2f}%",
            "Wilcoxon Cible (p-val)": f"p={p_val:.4f}" if not np.isnan(p_val) else "N/A"
        })
    target_table_df = pd.DataFrame(target_table)
    print("\n" + "=" * 90)
    print("ÉVALUATION EN AVAL : CIBLE Calories_Burned (kcal)")
    print("=" * 90)
    print(target_table_df.to_string(index=False))

    # -------------------------------------------------------------------------
    # 3. Moyenne globale sur l'ensemble des 14 régresseurs (140 runs par taux)
    # -------------------------------------------------------------------------
    global_table = []
    for lvl in levels:
        sub = df[df["missing_percent"] == lvl]
        r_all = sub["rmse_imp_reg"].values
        s_all = sub["rmse_imp_scalar"].values
        n_all = sub["rmse_imp_neutro"].values
        diff = n_all - r_all
        try:
            res_w = wilcoxon(n_all, r_all, zero_method='wilcox')
            stat, p_val = float(res_w.statistic), float(res_w.pvalue)
        except Exception:
            stat, p_val = np.nan, np.nan
        gain_pct = (r_all.mean() - n_all.mean()) / r_all.mean() * 100.0
        global_table.append({
            "Taux (%)": lvl,
            "RMSE Reg (Global)": f"{r_all.mean():.4f} ± {r_all.std():.4f}",
            "RMSE Scal (Global)": f"{s_all.mean():.4f} ± {s_all.std():.4f}",
            "RMSE Neutro (Global)": f"{n_all.mean():.4f} ± {n_all.std():.4f}",
            "Gain Global (%)": f"{gain_pct:+.2f}%",
            "Wilcoxon Global": f"p={p_val:.4e}" if not np.isnan(p_val) else "N/A"
        })
    global_table_df = pd.DataFrame(global_table)
    print("\n" + "=" * 90)
    print("BILAN GLOBAL TOUS RÉGRESSEURS CONFONDUS (140 RUNS PAR TAUX)")
    print("=" * 90)
    print(global_table_df.to_string(index=False))

    return summary_table_df, target_table_df, global_table_df


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else str(COMPARE_DIR / "ga_all_levels_summary.csv")
    run_statistical_analysis(path)
