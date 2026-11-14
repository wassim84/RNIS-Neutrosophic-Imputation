#!/usr/bin/env python3
"""
plot_more_comprehensive.py
Génère des visualisations avancées supplémentaires pour RNIS :
1. Trade-off PICP (Couverture) vs MPIW (Largeur d'intervalle) avec ligne de référence 90%
2. Impact sur la tâche avale (Rings) : RMSE Baseline vs RMSE Neutro
3. Analyse des variables retenues dans selected_chromosome.txt (corrélations + statut AG)
4. Analyse de l'Indétermination I et du déplacement neutrosophique (T - F)
"""

from rnis.paths import COMPARE_DIR, CONFIG_PATH, PHASE1_DIR, PLOTS_DIR
import os
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams.update({"font.size": 11, "font.family": "sans-serif"})

OUT_DIR = str(PLOTS_DIR)
os.makedirs(OUT_DIR, exist_ok=True)

# 1. Chargement des données agrégées Phase 2
agg_csv = str(COMPARE_DIR / "ga_all_levels_summary_aggregated.csv")
if os.path.exists(agg_csv):
    df_agg = pd.read_csv(agg_csv)
else:
    df_agg = None

# --- Plot 1: PICP & MPIW Trade-off ---
if df_agg is not None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))

    # PICP vs Missingness
    for reg, grp in df_agg.groupby("regressor"):
        marker = "o" if "CatBoost" in reg else "s"
        color = "#1f77b4" if "CatBoost" in reg else "#ff7f0e"
        ax1.plot(grp["missing_percent"], grp["picp_neutro_mean"] * 100,
                 marker=marker, lw=2.2, label=f"{reg} (Observed)", color=color)
        ax1.fill_between(grp["missing_percent"],
                         (grp["picp_neutro_mean"] - grp["picp_neutro_std"]) * 100,
                         (grp["picp_neutro_mean"] + grp["picp_neutro_std"]) * 100,
                         alpha=0.15, color=color)

    ax1.axhline(90.0, color="crimson", ls="--", lw=1.8, label="Theoretical target (90%)")
    ax1.set_xlabel("Missing Rate (%)")
    ax1.set_ylabel("PICP Coverage (%)")
    ax1.set_title("Out-of-Sample Coverage Quality (PICP)", fontweight="bold")
    ax1.set_ylim([0, 105])
    ax1.legend(loc="lower left", frameon=True)

    # MPIW vs Missingness
    for reg, grp in df_agg.groupby("regressor"):
        marker = "o" if "CatBoost" in reg else "s"
        color = "#1f77b4" if "CatBoost" in reg else "#ff7f0e"
        ax2.plot(grp["missing_percent"], grp["mpiw_neutro_mean"],
                 marker=marker, lw=2.2, label=f"{reg} MPIW", color=color)
        ax2.fill_between(grp["missing_percent"],
                         grp["mpiw_neutro_mean"] - grp["mpiw_neutro_std"],
                         grp["mpiw_neutro_mean"] + grp["mpiw_neutro_std"],
                         alpha=0.15, color=color)

    ax2.set_xlabel("Missing Rate (%)")
    ax2.set_ylabel("Mean Prediction Interval Width (MPIW)")
    ax2.set_title("Sharpness / Uncertainty Interval Width (MPIW)", fontweight="bold")
    ax2.legend(loc="upper left", frameon=True)

    plt.tight_layout()
    p1 = os.path.join(OUT_DIR, "picp_mpiw_tradeoff.png")
    plt.savefig(p1, dpi=200)
    plt.close()
    print(f"Saved: {p1}")

# --- Plot 2: Impact sur la tâche avale (Rings) ---
if df_agg is not None and "rmse_target_base_mean" in df_agg.columns:
    fig, ax = plt.subplots(figsize=(9, 5.5))
    rates = sorted(df_agg["missing_percent"].unique())

    for reg in df_agg["regressor"].unique():
        sub = df_agg[df_agg["regressor"] == reg].sort_values("missing_percent")
        ls_base = "--" if "Ridge" in reg else ":"
        ls_neutro = "-"
        color = "#2ca02c" if "CatBoost" in reg else "#d62728"
        
        ax.plot(sub["missing_percent"], sub["rmse_target_base_mean"],
                ls=ls_base, marker="x", lw=1.8, alpha=0.7,
                label=f"{reg} (Baseline)", color=color)
        ax.plot(sub["missing_percent"], sub["rmse_target_neutro_mean"],
                ls=ls_neutro, marker="o", lw=2.5,
                label=f"{reg} (+ Neutro GA)", color=color)

    ax.set_xlabel("Masking Rate (%)")
    ax.set_ylabel("Downstream Target RMSE (Rings)")
    ax.set_title("Downstream Task Performance (Age/Rings Prediction)", fontweight="bold")
    ax.legend(frameon=True)
    plt.tight_layout()
    p2 = os.path.join(OUT_DIR, "downstream_target_rings.png")
    plt.savefig(p2, dpi=200)
    plt.close()
    print(f"Saved: {p2}")

# --- Plot 3: Caractérisation des variables de selected_chromosome.txt ---
try:
    with open(CONFIG_PATH) as f:
        cfg = json.load(f)
    df = pd.read_csv(cfg["dataset_path"])
    target = cfg["target_main"]
    fmax = cfg["feature_max_corr"]

    corrs = df.drop(columns=[target]).corrwith(df[target]).abs().sort_values(ascending=True)

    # Lire les features retenues dans selected_chromosome.txt
    txt_path = str(PHASE1_DIR / "selected_chromosome.txt")
    selected_set = set()
    if os.path.exists(txt_path):
        with open(txt_path, "r", encoding="utf-8") as f:
            for line in f:
                if "|" in line and "Mandatory" in line or "Sélectionnée par AG" in line:
                    parts = [p.strip() for p in line.split("|")]
                    if len(parts) >= 2:
                        selected_set.add(parts[1])

    colors = []
    for feat in corrs.index:
        if feat == fmax:
            colors.append("#d62728") # Rouge (Mandatory)
        elif feat in selected_set:
            colors.append("#2ca02c") # Vert (Sélectionnée)
        else:
            colors.append("#7f7f7f") # Gris (Éliminée)

    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.barh(corrs.index, corrs.values, color=colors, edgecolor="black", alpha=0.85, height=0.65)

    ax.set_xlabel("Absolute Correlation with Target (Rings)")
    ax.set_title("GA Feature Selection (Binary Chromosome) — Abalone", fontweight="bold")
    
    # Légende personnalisée
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor="#d62728", edgecolor="black", label=f"Mandatory f_max ({fmax})"),
        Patch(facecolor="#2ca02c", edgecolor="black", label="Selected by GA (Bit=1)"),
        Patch(facecolor="#7f7f7f", edgecolor="black", label="Eliminated by GA (Bit=0)")
    ]
    ax.legend(handles=legend_elements, loc="lower right", frameon=True)
    plt.tight_layout()
    p3 = os.path.join(OUT_DIR, "feature_selection_weights.png")
    plt.savefig(p3, dpi=200)
    plt.close()
    print(f"Saved: {p3}")
except Exception as e:
    print(f"Error plotting feature selection: {e}")

# --- Plot 4: Indétermination I et déplacement neutrosophique ---
if df_agg is not None and "I_mean_mean" in df_agg.columns:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    # Indétermination I
    for reg, grp in df_agg.groupby("regressor"):
        marker = "o" if "CatBoost" in reg else "s"
        color = "#1f77b4" if "CatBoost" in reg else "#ff7f0e"
        ax1.plot(grp["missing_percent"], grp["I_mean_mean"],
                 marker=marker, lw=2.2, label=f"{reg}", color=color)

    ax1.set_xlabel("Missing Rate (%)")
    ax1.set_ylabel("Mean Indeterminacy (I)")
    ax1.set_title("Neutrosophic Indeterminacy Level (I)", fontweight="bold")
    ax1.set_ylim([0, 1.05])
    ax1.legend(loc="lower right", frameon=True)

    # Déplacement moyen shift
    for reg, grp in df_agg.groupby("regressor"):
        marker = "o" if "CatBoost" in reg else "s"
        color = "#1f77b4" if "CatBoost" in reg else "#ff7f0e"
        ax2.plot(grp["missing_percent"], grp["shift_mean_mean"],
                 marker=marker, lw=2.2, label=f"{reg}", color=color)

    ax2.axhline(0, color="gray", ls="--", lw=1)
    ax2.set_xlabel("Missing Rate (%)")
    ax2.set_ylabel("Mean Shift (alpha*T - gamma*F)")
    ax2.set_title("Mean Neutrosophic Center Shift", fontweight="bold")
    ax2.legend(loc="best", frameon=True)

    plt.tight_layout()
    p4 = os.path.join(OUT_DIR, "shift_indeterminacy_analysis.png")
    plt.savefig(p4, dpi=200)
    plt.close()
    print(f"Saved: {p4}")

print("All extra plots generated successfully!")
