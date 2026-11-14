from rnis.paths import PHASE1_DIR, PLOTS_DIR
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from pathlib import Path

# Load results
df = pd.read_csv(str(PHASE1_DIR / "imputation_results.csv"))

# Create output directory
out_dir = PLOTS_DIR
out_dir.mkdir(parents=True, exist_ok=True)

# Filter out MLP because it exploded (RMSE ~ 1e17)
df = df[df["imputer_name"] != "MLP"]

# Separate Statistical vs Regression
stat_df = df[df["imputer_type"] == "Statistical"]
reg_df = df[df["imputer_type"] == "Regression"]

# ---------------- Plot 1: Overall Comparison (Boxplot) ----------------
plt.figure(figsize=(10, 6))
sns.boxplot(x="imputer_type", y="rmse", data=df, palette="Set2")
plt.title("Distribution of RMSE: Statistical vs Regression Methods", fontsize=14)
plt.ylabel("RMSE (Lower is Better)")
plt.grid(True, alpha=0.3)
plt.savefig(out_dir / "stat_vs_reg_boxplot.png", dpi=300)
plt.close()

# ---------------- Plot 2: Trend over Missingness Mean vs Best Regressor ----------------
# Calculate mean of Statistical methods per level
stat_agg = stat_df.groupby("missing_percent")["rmse"].mean().reset_index()
stat_agg.rename(columns={"rmse": "Statistical (Avg)"}, inplace=True)

# Calculate Best Regression per level
reg_best = reg_df.groupby("missing_percent")["rmse"].min().reset_index()
reg_best.rename(columns={"rmse": "Regression (Best)"}, inplace=True)

merged = pd.merge(stat_agg, reg_best, on="missing_percent")

plt.figure(figsize=(12, 7))
plt.plot(merged["missing_percent"], merged["Statistical (Avg)"], 'o--', label="Statistical (Avg)", color='red', linewidth=2)
plt.plot(merged["missing_percent"], merged["Regression (Best)"], 's-', label="Best Regression", color='green', linewidth=2)

# Fill area to show gap
plt.fill_between(merged["missing_percent"], merged["Statistical (Avg)"], merged["Regression (Best)"], color='gray', alpha=0.1, label="Performance Gap")

plt.xlabel("Missingness (%)", fontsize=12)
plt.ylabel("RMSE", fontsize=12)
plt.title("Performance Gap: Statistical vs Regression Imputation", fontsize=14)
plt.legend()
plt.grid(True, alpha=0.3)

# Add annotations
for i, row in merged.iterrows():
    gap = row["Statistical (Avg)"] - row["Regression (Best)"]
    plt.annotate(f"Gap: {gap:.2f}", (row["missing_percent"], (row["Statistical (Avg)"] + row["Regression (Best)"])/2), 
                 ha='center', fontsize=9, color='blue')

plt.savefig(out_dir / "stat_vs_reg_gap.png", dpi=300)
plt.close()

# ---------------- Plot 3: Detailed Bar Chart at 70% Missingness ----------------
# Select data for 70%
df_70 = df[df["missing_percent"] == 70].sort_values("rmse")

plt.figure(figsize=(14, 8))
colors = ['red' if x == 'Statistical' else 'skyblue' for x in df_70['imputer_type']]
bars = plt.barh(df_70['imputer_name'], df_70['rmse'], color=colors, alpha=0.8)

plt.xlabel("RMSE")
plt.title("RMSE Comparison at 70% Missingness (Sorted)", fontsize=14)
plt.grid(True, axis='x', alpha=0.3)

# Add legend manually
from matplotlib.lines import Line2D
custom_lines = [Line2D([0], [0], color='red', lw=4),
                Line2D([0], [0], color='skyblue', lw=4)]
plt.legend(custom_lines, ['Statistical', 'Regression'])

for bar in bars:
    width = bar.get_width()
    plt.text(width, bar.get_y() + bar.get_height()/2, f'{width:.3f}', ha='left', va='center', fontsize=9)

plt.tight_layout()
plt.savefig(out_dir / "stat_vs_reg_bar_70pct.png", dpi=300)
plt.close()

print(f"Comparison plots saved to {out_dir}")
