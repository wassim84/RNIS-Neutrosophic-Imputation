#!/usr/bin/env python3
"""
export_selected_chromosome.py
Runs feature selection by genetic algorithm (GA-FS)
and exports the selected chromosome to phase1_results/selected_chromosome.txt,
with a convergence plot.
"""

from rnis.paths import CONFIG_PATH, PHASE1_DIR, PLOTS_DIR
import os
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from rnis.core.ga_feature_selection import run_ga_feature_selection, final_validation

def main():
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    dataset_path = cfg["dataset_path"]
    target = cfg["target_main"]
    fmax = cfg["feature_max_corr"]

    df = pd.read_csv(dataset_path)
    columns = [c for c in df.columns if c != target]
    mandatory_idx = columns.index(fmax)

    X = df[columns].values.astype(float)
    y = df[target].values.astype(float)

    print("=" * 70)
    print("GA FEATURE SELECTION (GA-FS)")
    print(f"Dataset: {dataset_path} (Shape: {df.shape})")
    print(f"Target: {target} | Mandatory feature: {fmax} (idx={mandatory_idx})")
    print("=" * 70)

    fs_cfg = cfg.get("feature_selection", {})
    pop_size = int(fs_cfg.get("ga_pop", 40))
    n_gens = int(fs_cfg.get("ga_gen", 30))
    cx_pb = float(fs_cfg.get("cx_pb", 0.7))
    mut_pb = float(fs_cfg.get("mut_pb", 0.02))
    alpha = float(fs_cfg.get("alpha_penalty", 0.01))

    best_chrom, history = run_ga_feature_selection(
        X, y,
        population_size=pop_size,
        generations=n_gens,
        cx_pb=cx_pb,
        mut_pb=mut_pb,
        alpha_penalty=alpha,
        mandatory_idx=mandatory_idx,
        random_state=42,
        verbose=True
    )

    selected_indices, val_rmse, val_r2 = final_validation(
        best_chrom, X, y, random_state=42, cv=5
    )
    selected_names = [columns[i] for i in selected_indices]

    n_total = len(columns)
    n_sel = len(selected_indices)
    n_elim = n_total - n_sel
    reduc_pct = (n_elim / n_total) * 100.0

    print("\n" + "=" * 70)
    print("GA-FS RESULTS:")
    print(f"Best Chromosome: {best_chrom.tolist()}")
    print(f"Selected: {n_sel}/{n_total} features ({reduc_pct:.2f}% reduction)")
    print(f"Selected feature names: {selected_names}")
    print(f"CV RMSE: {val_rmse:.4f} | CV R2: {val_r2:.4f}")
    print("=" * 70)

    # 1. Export text file
    os.makedirs(str(PHASE1_DIR), exist_ok=True)
    txt_path = os.path.join(str(PHASE1_DIR), "selected_chromosome.txt")

    content = [
        "=" * 80,
        "FEATURE SELECTION BY GENETIC ALGORITHM (GA-FS)",
        "=" * 80,
        f"Dataset Path              : {dataset_path}",
        f"Target Main (y)           : {target}",
        f"Feature Max Corr (f_max)  : {fmax} (forced to 1)",
        f"Total chromosome length   : {n_total} bits",
        "Random seed               : 42",
        "=" * 80 + "\n",
        f"1. FINAL BINARY CHROMOSOME ({n_total} bits):",
        "-" * 80,
        str(best_chrom.tolist()),
        "",
        f"Number of 1s (selected features)    : {n_sel}",
        f"Number of 0s (removed features)     : {n_elim}",
        f"Dataset reduction rate              : {reduc_pct:.2f} %\n",
        f"2. DETAILS OF THE SELECTED FEATURES ({n_sel}):",
        "-" * 80,
        f"Index | {'Feature name':<25} | Role / status",
        "-" * 80,
    ]
    for idx in selected_indices:
        name = columns[idx]
        role = "Mandatory (f_max - max correlation)" if idx == mandatory_idx else "Selected by the GA"
        content.append(f"{idx:5d} | {name:<25} | {role}")
    content.extend([
        "-" * 80 + "\n",
        "3. PERFORMANCE AFTER FINAL VALIDATION (RandomForest + KFold-5):",
        "-" * 80,
        f"RMSE CV : {val_rmse:.4f}",
        f"R² CV   : {val_r2:.4f} ({val_r2 * 100:.1f}% of variance explained)",
        "=" * 80,
    ])

    with open(txt_path, "w", encoding="utf-8") as f:
        f.write("\n".join(content))
    print(f"Successfully saved: {txt_path}")

    # 2. Convergence plot
    os.makedirs(str(PLOTS_DIR), exist_ok=True)
    gens = [h["gen"] for h in history]
    fits = [h["best_fitness"] for h in history]
    nfeat = [h["n_features"] for h in history]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
    ax1.plot(gens, fits, "b-o", ms=4, lw=1.5)
    ax1.set_ylabel("Penalized RMSE (Proxy)")
    ax1.set_title(f"GA Feature Selection Convergence — {os.path.basename(dataset_path)}")
    ax1.grid(True, alpha=0.3)

    ax2.plot(gens, nfeat, "g-s", ms=4, lw=1.5)
    ax2.set_xlabel("Generation")
    ax2.set_ylabel("Number of Selected Features")
    ax2.grid(True, alpha=0.3)
    plt.tight_layout()
    plot_path = os.path.join(str(PLOTS_DIR), "ga_fs_convergence.png")
    plt.savefig(plot_path, dpi=150)
    plt.close()
    print(f"Saved convergence plot: {plot_path}")

if __name__ == "__main__":
    main()
