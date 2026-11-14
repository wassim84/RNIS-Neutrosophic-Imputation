#!/usr/bin/env python3
"""
Plot comparison of Phase 1 imputation methods vs Phase 2 Neutrosophic imputation.
"""

from rnis.paths import COMPARE_DIR, PHASE1_DIR, PLOTS_DIR
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

# Load results
# Load results
p1_path = (COMPARE_DIR / "all_methods_target_metrics.csv")
if not p1_path.exists():
    p1_path = (PHASE1_DIR / "imputation_results.csv")
phase1_results = pd.read_csv(p1_path)

p2_path = (COMPARE_DIR / "ga_all_levels_summary.csv")
phase2_results = pd.read_csv(p2_path)
if "seed" in phase2_results.columns:
    phase2_results = phase2_results.groupby(["missing_percent", "regressor"], as_index=False).mean(numeric_only=True)

# Create output directory
out_dir = PLOTS_DIR
out_dir.mkdir(parents=True, exist_ok=True)

# ---------------- Plot 1: RMSE by Missingness Level ----------------
fig, ax = plt.subplots(figsize=(12, 7))

# Get unique imputers and missingness levels
imputers = phase1_results["imputer_name"].unique()
missing_levels = sorted(phase1_results["missing_percent"].unique())

# Filter out extreme outliers for better visualization
phase1_filtered = phase1_results[phase1_results["rmse"] < 50000]

# Plot each imputer
for imputer in imputers:
    data = phase1_filtered[phase1_filtered["imputer_name"] == imputer]
    if len(data) > 0:
        ax.plot(data["missing_percent"], data["rmse"], marker='o', label=imputer, alpha=0.7)

# Add Neutrosophic as horizontal line (evaluated at 70% missingness)
neutro_rmse = phase2_results["neutro_rmse"].values[0]
ax.axhline(y=neutro_rmse, color='red', linestyle='--', linewidth=2, label=f'Neutrosophic (RMSE={neutro_rmse:.0f})')

ax.set_xlabel("Missingness (%)", fontsize=12)
ax.set_ylabel("RMSE", fontsize=12)
ax.set_title("RMSE Comparison: Phase 1 Imputers vs Phase 2 Neutrosophic", fontsize=14)
ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=9)
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(out_dir / "rmse_by_missingness.png", dpi=150, bbox_inches='tight')
plt.close()

# ---------------- Plot 2: Best Imputers at Each Missingness Level ----------------
fig, axes = plt.subplots(1, 3, figsize=(15, 5))

metrics = ["rmse", "mae", "r2"]
titles = ["RMSE (lower is better)", "MAE (lower is better)", "R² (higher is better)"]

for ax, metric, title in zip(axes, metrics, titles):
    # Get best imputer at each missingness level
    best_per_level = []
    for level in missing_levels:
        level_data = phase1_results[phase1_results["missing_percent"] == level]
        if metric == "r2":
            best_idx = level_data[metric].idxmax()
        else:
            best_idx = level_data[metric].idxmin()
        best_per_level.append({
            "missing_percent": level,
            "imputer_name": level_data.loc[best_idx, "imputer_name"],
            metric: level_data.loc[best_idx, metric]
        })
    best_df = pd.DataFrame(best_per_level)
    
    # Plot best Phase 1 results
    ax.bar(best_df["missing_percent"] - 2, best_df[metric], width=4, label="Best Phase 1", alpha=0.7)
    
    # Add Neutrosophic result at 70%
    if metric == "rmse":
        col_name = "neutro_rmse"
    elif metric == "mae":
        col_name = "neutro_mae"
    elif metric == "r2":
        col_name = "neutro_r2"
    else:
        col_name = metric
        
    neutro_val = phase2_results[col_name].values[0]
    ax.bar([70 + 2], [neutro_val], width=4, label="Neutrosophic", color='red', alpha=0.7)
    
    ax.set_xlabel("Missingness (%)")
    ax.set_ylabel(metric.upper())
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(out_dir / "best_imputers_comparison.png", dpi=150, bbox_inches='tight')
plt.close()

# ---------------- Plot 3: Bar Chart at 70% Missingness ----------------
fig, ax = plt.subplots(figsize=(14, 6))

# Filter Phase 1 results at 70% missingness
phase1_70 = phase1_results[phase1_results["missing_percent"] == 70].copy()
phase1_70 = phase1_70[phase1_70["rmse"] < 50000]  # Filter outliers

# Add Neutrosophic
neutro_row = phase2_results.copy()
neutro_row["imputer_name"] = "Neutrosophic"
neutro_row["rmse"] = neutro_row["neutro_rmse"]
neutro_row["mae"] = neutro_row["neutro_mae"]
neutro_row["r2"] = neutro_row["neutro_r2"]
all_results = pd.concat([phase1_70[["imputer_name", "rmse", "mae", "r2"]], 
                         neutro_row[["imputer_name", "rmse", "mae", "r2"]]], ignore_index=True)

# Sort by RMSE
all_results = all_results.sort_values("rmse")

colors = ['red' if name == 'Neutrosophic' else 'steelblue' for name in all_results["imputer_name"]]
bars = ax.bar(range(len(all_results)), all_results["rmse"], color=colors)

ax.set_xticks(range(len(all_results)))
ax.set_xticklabels(all_results["imputer_name"], rotation=45, ha='right')
ax.set_ylabel("RMSE")
ax.set_title("RMSE Comparison at 70% Missingness (Phase 1 vs Neutrosophic)", fontsize=14)
ax.grid(True, alpha=0.3, axis='y')

# Add value labels on bars
for bar, val in zip(bars, all_results["rmse"]):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 200, 
            f'{val:.0f}', ha='center', va='bottom', fontsize=8)

plt.tight_layout()
plt.savefig(out_dir / "rmse_at_70_percent.png", dpi=150, bbox_inches='tight')
plt.close()

# ---------------- Plot 4: Summary Table ----------------
fig, ax = plt.subplots(figsize=(10, 4))
ax.axis('off')

# Create summary data
summary_data = [
    ["Method", "RMSE", "MAE", "R²"],
    ["Best Phase 1 (RandomForest)", f"{phase1_results.loc[phase1_results['rmse'].idxmin(), 'rmse']:.2f}",
     f"{phase1_results.loc[phase1_results['rmse'].idxmin(), 'mae']:.2f}",
     f"{phase1_results.loc[phase1_results['rmse'].idxmin(), 'r2']:.4f}"],
    ["Neutrosophic", f"{phase2_results['neutro_rmse'].values[0]:.2f}",
     f"{phase2_results['neutro_mae'].values[0]:.2f}",
     f"{phase2_results['neutro_r2'].values[0]:.4f}"]
]

table = ax.table(cellText=summary_data, loc='center', cellLoc='center',
                 colWidths=[0.3, 0.2, 0.2, 0.2])
table.auto_set_font_size(False)
table.set_fontsize(11)
table.scale(1.2, 1.8)

# Style header row
for j in range(4):
    table[(0, j)].set_facecolor('#4472C4')
    table[(0, j)].set_text_props(color='white', fontweight='bold')

ax.set_title("Summary: Best Phase 1 vs Phase 2 Neutrosophic", fontsize=14, pad=20)
plt.savefig(out_dir / "summary_table.png", dpi=150, bbox_inches='tight')
plt.close()

print(f"Plots saved to {out_dir}/")
print("  - rmse_by_missingness.png")
print("  - best_imputers_comparison.png")
print("  - rmse_at_70_percent.png")
print("  - summary_table.png")
