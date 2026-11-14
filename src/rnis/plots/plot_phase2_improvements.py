
from rnis.paths import COMPARE_DIR, PLOTS_DIR
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import os
import glob
import numpy as np

def main():
    # Setup paths
    # Use relative paths assuming execution from project root
    base_dir = COMPARE_DIR
    out_dir = PLOTS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Scanning for results in {base_dir}...")
    
    summary_csv = base_dir / "ga_all_levels_summary.csv"
    if summary_csv.exists():
        full_df = pd.read_csv(summary_csv)
        if "neutro_rmse_full" not in full_df.columns and "neutro_rmse" in full_df.columns:
            full_df["neutro_rmse_full"] = full_df["neutro_rmse"]
        if "improvement_pct" not in full_df.columns and "baseline_rmse" in full_df.columns and "neutro_rmse" in full_df.columns:
            full_df["improvement_pct"] = ((full_df["baseline_rmse"] - full_df["neutro_rmse"]) / full_df["baseline_rmse"]) * 100
        full_df.to_csv(out_dir / "all_phase2_summary.csv", index=False)
        print(f"Loaded {summary_csv} directly. Records: {len(full_df)}")
    else:
        summary_files = list(base_dir.rglob("summary_run.csv"))
        if not summary_files:
            print("No summary files found.")
            return
        all_rows = []
        for f in summary_files:
            try:
                missing_dir = f.parent.parent.name
                mp = int(missing_dir.replace("missing_", "")) if "missing_" in missing_dir and missing_dir.replace("missing_", "").isdigit() else -1
                df = pd.read_csv(f)
                df["missing_percent"] = mp
                if "improvement_pct" not in df.columns:
                    col_n = "neutro_rmse" if "neutro_rmse" in df.columns else "neutro_rmse_full"
                    if "baseline_rmse" in df.columns and col_n in df.columns:
                        df["improvement_pct"] = ((df["baseline_rmse"] - df[col_n]) / df["baseline_rmse"]) * 100
                all_rows.append(df)
            except Exception as e:
                print(f"Skipping {f}: {e}")
        if not all_rows:
            return
        full_df = pd.concat(all_rows, ignore_index=True)
        full_df.to_csv(out_dir / "all_phase2_summary.csv", index=False)
    
    # Save aggregated csv
    full_df.to_csv(out_dir / "all_phase2_summary.csv", index=False)
    print(f"Aggregated summary saved to {out_dir / 'all_phase2_summary.csv'}")
    print(f"Total records: {len(full_df)}")

    # Set style
    sns.set(style="whitegrid")

    # 2. Heatmap of Improvement %
    # Pivot: Index=Regressor, Columns=Missingness, Values=Improvement%
    try:
        if "regressor" in full_df.columns and "missing_percent" in full_df.columns and "improvement_pct" in full_df.columns:
            pivot_df = full_df.pivot_table(index="regressor", columns="missing_percent", values="improvement_pct", aggfunc="mean")
            plt.figure(figsize=(12, 8))
            sns.heatmap(pivot_df, annot=True, fmt=".1f", cmap="RdYlGn", center=0, cbar_kws={'label': 'RMSE Improvement (%)'})
            plt.title("Neutrosophic GA Improvement % over Classical Baseline")
            plt.tight_layout()
            plt.savefig(out_dir / "heatmap_improvement.png", dpi=300)
            plt.close()
            print("heatmap_improvement.png saved.")
    except Exception as e:
        print(f"Heatmap failed: {e}")

    # 3. Scatter Plot: Baseline vs Neutrosophic RMSE
    try:
        if "baseline_rmse" in full_df.columns and "neutro_rmse_full" in full_df.columns:
            plt.figure(figsize=(10, 10))
            # Plot y=x line
            max_val = max(full_df["baseline_rmse"].max(), full_df["neutro_rmse_full"].max())
            min_val = min(full_df["baseline_rmse"].min(), full_df["neutro_rmse_full"].min())
            
            plt.plot([min_val, max_val], [min_val, max_val], 'k--', alpha=0.5, label="No Improvement")
            
            sns.scatterplot(data=full_df, x="baseline_rmse", y="neutro_rmse_full", hue="missing_percent", style="regressor", s=100, palette="viridis")
            plt.xlabel("Baseline RMSE (Classical)")
            plt.ylabel("Neutrosophic GA RMSE")
            plt.title("Baseline vs Neutrosophic Performance (Lower is Better)")
            plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
            plt.tight_layout()
            plt.savefig(out_dir / "scatter_baseline_vs_neutro.png", dpi=300)
            plt.close()
            print("scatter_baseline_vs_neutro.png saved.")
    except Exception as e:
        print(f"Scatter plot failed: {e}")

    # 4. Bar Plot: Best Regressor per Missing Level
    try:
        if "missing_percent" in full_df.columns and "neutro_rmse_full" in full_df.columns:
            # Identify best regressor (minimum neutro_rmse_full) for each missing level
            best_indices = full_df.groupby("missing_percent")["neutro_rmse_full"].idxmin()
            best_df = full_df.loc[best_indices].sort_values("missing_percent")
            
            # Melt for side-by-side bar plot
            # Check for value_vars existence
            vars_to_melt = [col for col in ["baseline_rmse", "neutro_rmse_full"] if col in best_df.columns]
            if len(vars_to_melt) == 2:
                melted = best_df.melt(id_vars=["missing_percent", "regressor"], value_vars=vars_to_melt, var_name="Type", value_name="RMSE")
                melted["Type"] = melted["Type"].map({"baseline_rmse": "Baseline", "neutro_rmse_full": "Neutrosophic GA"})
                
                plt.figure(figsize=(12, 6))
                barplot = sns.barplot(data=melted, x="missing_percent", y="RMSE", hue="Type", palette=["#3498db", "#e74c3c"])
                
                plt.xlabel("Missingness % (Best Regressor)")
                plt.title("Best Method Performance per Level: Baseline vs Neutrosophic")
                plt.tight_layout()
                plt.savefig(out_dir / "barplot_best_per_level.png", dpi=300)
                plt.close()
                print("barplot_best_per_level.png saved.")
    except Exception as e:
        print(f"Bar plot failed: {e}")

    # 5. Boxplot of Improvement Distribution
    try:
        if "improvement_pct" in full_df.columns:
            plt.figure(figsize=(10, 6))
            sns.boxplot(data=full_df, x="improvement_pct", color="skyblue")
            sns.swarmplot(data=full_df, x="improvement_pct", color=".25")
            plt.axvline(x=0, color='r', linestyle='--')
            plt.xlabel("RMSE Improvement (%)")
            plt.title("Distribution of Performance Improvement across all Models/Levels")
            plt.tight_layout()
            plt.savefig(out_dir / "boxplot_improvement.png", dpi=300)
            plt.close()
            print("boxplot_improvement.png saved.")
    except Exception as e:
        print(f"Box plot failed: {e}")

if __name__ == "__main__":
    main()
