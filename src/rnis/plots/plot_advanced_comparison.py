
from rnis.paths import COMPARE_DIR, PLOTS_DIR
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from mpl_toolkits.mplot3d import Axes3D
from pathlib import Path

# Load data - relative path
df = pd.read_csv(str(COMPARE_DIR / "ga_all_levels_summary.csv"))
if "seed" in df.columns:
    df = df.groupby(["missing_percent", "regressor"], as_index=False).mean(numeric_only=True)
out_dir = PLOTS_DIR
out_dir.mkdir(parents=True, exist_ok=True)

# Set style
sns.set_style("whitegrid")

# 1. 3D Surface Plot: RMSE Comparison
def plot_3d_comparison(df, metric="rmse"):
    fig = plt.figure(figsize=(14, 8))
    ax = fig.add_subplot(111, projection='3d')

    pivot_baseline = df.pivot_table(index="regressor", columns="missing_percent", values=f"baseline_{metric}", aggfunc="mean")
    pivot_neutro = df.pivot_table(index="regressor", columns="missing_percent", values=f"neutro_{metric}", aggfunc="mean")

    x = pivot_baseline.columns.astype(int)
    y = np.arange(len(pivot_baseline.index))
    X, Y = np.meshgrid(x, y)

    # Plot Baseline Surface
    surf1 = ax.plot_surface(X, Y, pivot_baseline.values, cmap='Blues', alpha=0.6, label='Baseline')
    
    # Plot Neutrosophic Surface
    surf2 = ax.plot_surface(X, Y, pivot_neutro.values, cmap='Reds', alpha=0.7, label='Neutrosophic')

    ax.set_xlabel("Missingness (%)", fontsize=12)
    ax.set_yticks(y)
    ax.set_yticklabels(pivot_baseline.index, fontsize=10, rotation=-15, ha='left')
    ax.set_ylabel("Regressor", fontsize=12)
    ax.set_zlabel(f"{metric.upper()} Score", fontsize=12)
    ax.set_title(f"3D Comparison: Baseline vs Neutrosophic ({metric.upper()})", fontsize=15)
    
    # Custom Legend
    from matplotlib.patches import Patch
    legend_elements = [Patch(facecolor='blue', edgecolor='b', alpha=0.6, label='Baseline'),
                       Patch(facecolor='red', edgecolor='r', alpha=0.7, label='Neutrosophic')]
    ax.legend(handles=legend_elements, loc='upper left')

    plt.tight_layout()
    plt.savefig(out_dir / f"3d_surface_comparison_{metric}.png", dpi=150)
    print(f"Saved: 3d_surface_comparison_{metric}.png")
    plt.close()

# 2. Detailed Grouped Bar Plot per Missingness Level
def plot_grouped_bar_per_level(df, metric="rmse"):
    missing_levels = sorted(df["missing_percent"].unique())
    num_levels = len(missing_levels)
    
    # Create subplots grid
    cols = 2
    rows = (num_levels + 1) // 2
    fig, axes = plt.subplots(rows, cols, figsize=(16, 5 * rows))
    axes = axes.flatten()

    for idx, level in enumerate(missing_levels):
        ax = axes[idx]
        subset = df[df["missing_percent"] == level].sort_values(f"neutro_{metric}")
        
        # Determine bar positions
        x = np.arange(len(subset))
        width = 0.35
        
        # Plot bars
        ax.bar(x - width/2, subset[f"baseline_{metric}"], width, label='Baseline', color='steelblue', alpha=0.7)
        ax.bar(x + width/2, subset[f"neutro_{metric}"], width, label='Neutrosophic', color='firebrick', alpha=0.9)
        
        ax.set_xticks(x)
        ax.set_xticklabels(subset["regressor"], rotation=45, ha='right')
        ax.set_title(f"Comparison at {level}% Missingness ({metric.upper()})")
        ax.set_ylabel(metric.upper())
        ax.legend()
        ax.grid(axis='y', alpha=0.3)

    # Hide unused axes
    for i in range(idx + 1, len(axes)):
        axes[i].axis('off')

    plt.tight_layout()
    plt.savefig(out_dir / f"grouped_bar_detailed_{metric}.png", dpi=150)
    print(f"Saved: grouped_bar_detailed_{metric}.png")
    plt.close()

# 3. Aggregated Line Plot with Confidence Intervals
def plot_aggregated_trends(df):
    fig, ax = plt.subplots(figsize=(12, 6))
    
    # Melt dataframe for easier plotting with seaborn
    melted = []
    for _, row in df.iterrows():
        melted.append({
            "missing_percent": row["missing_percent"],
            "method": "Baseline",
            "rmse": row["baseline_rmse"]
        })
        melted.append({
            "missing_percent": row["missing_percent"],
            "method": "Neutrosophic",
            "rmse": row["neutro_rmse"]
        })
    df_melted = pd.DataFrame(melted)

    # Plot Trend
    sns.lineplot(data=df_melted, x="missing_percent", y="rmse", hue="method", 
                 style="method", markers=True, dashes=False, ax=ax, palette=["steelblue", "firebrick"])
    
    ax.set_title("Overall RMSE Trend: Baseline vs Neutrosophic (Aggregated across Regressors)")
    ax.set_ylabel("RMSE")
    ax.set_xlabel("Missingness (%)")
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(out_dir / "aggregated_trend_comparison.png", dpi=150)
    print(f"Saved: aggregated_trend_comparison.png")
    plt.close()

# Execute plots
try:
    plot_3d_comparison(df, "rmse")
    plot_grouped_bar_per_level(df, "rmse")
    plot_aggregated_trends(df)
    print("All advanced plots generated successfully.")
except Exception as e:
    print(f"Error generating plots: {e}")
