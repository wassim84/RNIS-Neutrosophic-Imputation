from rnis.paths import COMPARE_DIR, PLOTS_DIR
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from pathlib import Path

# Load data
input_path = str(COMPARE_DIR / "ga_all_levels_summary.csv")
output_dir = (PLOTS_DIR / "new_comparisons")
output_dir.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(input_path)
if "seed" in df.columns:
    df = df.groupby(["regressor", "missing_percent"], as_index=False).mean(numeric_only=True)

# Ensure style
sns.set_theme(style="whitegrid", context="paper")

def plot_heatmaps(df, metric="rmse"):
    """
    Generates heatmaps for Baseline, Neutrosophic, and Improvement %.
    """
    print(f"Generating Heatmaps for {metric}...")
    
    # 1. Pivot for Baseline
    pivot_base = df.pivot(index="regressor", columns="missing_percent", values=f"baseline_{metric}")
    
    # 2. Pivot for Neutrosophic
    pivot_neutro = df.pivot(index="regressor", columns="missing_percent", values=f"neutro_{metric}")
    
    # 3. Pivot for Improvement (Negative improvement for error metrics means bad, but here typically improvement_pct is (Base-New)/Base * 100)
    # Let's calculate it fresh to be sure: percent reduction in error
    # improvement = (baseline - neutro) / baseline * 100
    improvement_calc = (pivot_base - pivot_neutro) / pivot_base * 100
    
    fig, axes = plt.subplots(1, 3, figsize=(24, 8), sharey=True)
    
    # Baseline Heatmap
    sns.heatmap(pivot_base, ax=axes[0], cmap="viridis_r", annot=True, fmt=".3f", cbar_kws={'label': f'{metric.upper()} (Lower is Better)'})
    axes[0].set_title(f"Baseline {metric.upper()}")
    axes[0].set_ylabel("Regressor")
    axes[0].set_xlabel("Missingness (%)")
    
    # Neutrosophic Heatmap
    sns.heatmap(pivot_neutro, ax=axes[1], cmap="viridis_r", annot=True, fmt=".3f", cbar_kws={'label': f'{metric.upper()} (Lower is Better)'})
    axes[1].set_title(f"Neutrosophic GA {metric.upper()}")
    axes[1].set_xlabel("Missingness (%)")
    
    # Improvement Heatmap
    # Diverging colormap: Red = Negative Improvement (Worse), Green = Positive Improvement (Better)
    sns.heatmap(improvement_calc, ax=axes[2], cmap="RdYlGn", center=0, annot=True, fmt=".1f", cbar_kws={'label': 'Improvement %'})
    axes[2].set_title(f"Improvement % (Green = GA Better)")
    axes[2].set_xlabel("Missingness (%)")
    
    plt.tight_layout()
    save_path = output_dir / f"heatmap_comparison_{metric}.png"
    plt.savefig(save_path, dpi=150)
    print(f"Saved {save_path}")
    plt.close()

def plot_facet_comparison(df, metric="rmse"):
    """
    Facet grid line plot: One subplot per regressor, comparing Baseline Vs Neutrosophic across missingness.
    """
    print(f"Generating Facet Grid for {metric}...")
    
    # Melt for seaborn
    melted = []
    for _, row in df.iterrows():
        melted.append({
            "regressor": row["regressor"],
            "missing_percent": row["missing_percent"],
            "Method": "Baseline",
            "Score": row[f"baseline_{metric}"]
        })
        melted.append({
            "regressor": row["regressor"],
            "missing_percent": row["missing_percent"],
            "Method": "Neutrosophic GA",
            "Score": row[f"neutro_{metric}"]
        })
    df_long = pd.DataFrame(melted)
    
    g = sns.FacetGrid(df_long, col="regressor", col_wrap=4, height=4, sharey=False)
    g.map(sns.lineplot, "missing_percent", "Score", "Method", palette=["steelblue", "firebrick"], markers=True, dashes=False)
    g.add_legend()
    g.set_axis_labels("Missingness (%)", f"{metric.upper()}")
    g.set_titles("{col_name}")
    
    save_path = output_dir / f"facet_comparison_{metric}.png"
    g.savefig(save_path, dpi=150)
    print(f"Saved {save_path}")
    plt.close()

def plot_regressor_ranking_bump_chart(df, metric="rmse"):
    """
    Bump chart showing the rank of each regressor within the Neutrosophic approach across missing levels.
    """
    print(f"Generating Ranking Bump Chart for {metric}...")
    
    # Filter only relevant columns
    subset = df[["regressor", "missing_percent", f"neutro_{metric}"]].copy()
    
    # Rank regressors for each missing_percent group
    subset["Rank"] = subset.groupby("missing_percent")[f"neutro_{metric}"].rank(method="dense", ascending=True) # Rank 1 is lowest error (best)
    
    plt.figure(figsize=(14, 8))
    
    # Create the bump chart
    sns.lineplot(data=subset, x="missing_percent", y="Rank", hue="regressor", marker='o', linewidth=3, palette="tab10")
    
    # Invert Y axis so Rank 1 is at top
    plt.gca().invert_yaxis()
    plt.yticks(sorted(subset["Rank"].unique()))
    plt.ylabel("Rank (1 = Best Performance)")
    plt.xlabel("Missingness (%)")
    plt.title(f"Regressor Ranking Stability (Neutrosophic GA - {metric.upper()})")
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    
    plt.tight_layout()
    save_path = output_dir / f"regressor_ranking_bump_{metric}.png"
    plt.savefig(save_path, dpi=150)
    print(f"Saved {save_path}")
    plt.close()

if __name__ == "__main__":
    try:
        plot_heatmaps(df, "rmse")
        plot_facet_comparison(df, "rmse")
        plot_regressor_ranking_bump_chart(df, "rmse")
        print("All new comparisons generated successfully.")
    except Exception as e:
        print(f"Error: {e}")
