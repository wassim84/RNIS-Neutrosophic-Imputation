
from rnis.paths import COMPARE_DIR, PLOTS_DIR
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

def main():
    # Input file
    # Using relative paths assuming execution from project root
    input_csv = (COMPARE_DIR / "regressor_rankings.csv")
    out_dir = PLOTS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    if not input_csv.exists():
        print(f"Error: {input_csv} not found.")
        return

    try:
        df = pd.read_csv(input_csv)
    except Exception as e:
        print(f"Error reading {input_csv}: {e}")
        return
    
    # Ensure proper types
    if 'rank' in df.columns:
        df['rank'] = df['rank'].astype(int)
    if 'missing_percent' in df.columns:
        df['missing_percent'] = df['missing_percent'].astype(int)

    # set style
    sns.set_theme(style="whitegrid")

    # --- Plot 1: Bump Chart (Line plot of Rank over Missingness) ---
    try:
        plt.figure(figsize=(14, 8))
        
        # We want rank 1 at the top, so we'll invert the y-axis later or rely on the plot
        # Using a lineplot
        if 'regressor' in df.columns:
            palette = sns.color_palette("tab20", n_colors=df['regressor'].nunique())
            
            sns.lineplot(
                data=df, 
                x="missing_percent", 
                y="rank", 
                hue="regressor", 
                marker="o", 
                linewidth=3,
                palette=palette
            )
        
            # Invert Y axis so Rank 1 is at top
            plt.gca().invert_yaxis()
            
            # Set y-ticks to be integers 1 to max_rank
            max_rank = df['rank'].max()
            plt.yticks(range(1, max_rank + 1))
            
            plt.title("Regressor Performance Ranking vs Missingness Level (Phase 2)", fontsize=16)
            plt.xlabel("Missingness (%)", fontsize=12)
            plt.ylabel("Rank (1 = Best)", fontsize=12)
            plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', title="Regressor")
            plt.tight_layout()
            
            out_bump = out_dir / "regressor_ranking_bumpchart.png"
            plt.savefig(out_bump, dpi=300)
            print(f"Saved Bump Chart to {out_bump}")
            plt.close()
    except Exception as e:
        print(f"Error creating bump chart: {e}")

    # --- Plot 2: Ranking Heatmap ---
    try:
        # Pivot: Index=Regressor, Columns=Missingness, Value=Rank
        if 'regressor' in df.columns and 'missing_percent' in df.columns:
            pivot_rank = df.pivot(index="regressor", columns="missing_percent", values="rank")
            
            # Sort pivot by average rank for better readability
            pivot_rank['avg_rank'] = pivot_rank.mean(axis=1)
            pivot_rank = pivot_rank.sort_values('avg_rank', ascending=True)
            pivot_rank = pivot_rank.drop(columns=['avg_rank'])
        
            plt.figure(figsize=(10, 10))
            # Annotate with Rank integer
            # Cmap: 'viridis_r' or similar so 1 (Best) is distinctive. 
            # Usually low number = good -> Green/Blue, High number = bad -> Red? 
            # Let's use standard reversed coolwarm or viridis_r.
            sns.heatmap(pivot_rank, annot=True, fmt=".0f", cmap="RdYlBu_r", linewidths=.5)
            
            plt.title("Heatmap of Regressor Ranks (1 = Best)", fontsize=16)
            plt.xlabel("Missingness (%)")
            plt.ylabel("Regressor (Sorted by Avg Rank)")
            plt.tight_layout()
            
            out_heat = out_dir / "regressor_ranking_heatmap.png"
            plt.savefig(out_heat, dpi=300)
            print(f"Saved Heatmap to {out_heat}")
            plt.close()
    except Exception as e:
        print(f"Error creating heatmap: {e}")

    # --- Plot 3: RMSE Comparison Bar Plot (Top 5 Overall) ---
    try:
        # Just to give context on *how* good the top ranks are
        # Filter for just the last missingness level processed, or average?
        # Let's do Average Rank bar plot
        if 'regressor' in df.columns:
            avg_ranks = df.groupby("regressor")['rank'].mean().sort_values()
            
            plt.figure(figsize=(12, 6))
            # Fix FutureWarning: Passing palette without hue
            # Assign x variable to hue and set legend=False
            barplot = sns.barplot(x=avg_ranks.index, y=avg_ranks.values, hue=avg_ranks.index, palette="viridis", legend=False)
            plt.title("Average Rank across all Missing Levels (Lower is Better)", fontsize=16)
            plt.ylabel("Average Rank")
            plt.xlabel("Regressor")
            plt.xticks(rotation=45, ha='right')
            plt.tight_layout()
            
            out_bar = out_dir / "regressor_avg_rank.png"
            plt.savefig(out_bar, dpi=300)
            print(f"Saved Avg Rank Bar Plot to {out_bar}")
            plt.close()
    except Exception as e:
        print(f"Error creating avg rank bar plot: {e}")

if __name__ == "__main__":
    main()
