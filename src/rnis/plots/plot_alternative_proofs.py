
from rnis.paths import COMPARE_DIR, PLOTS_DIR
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from pathlib import Path

def main():
    # Setup paths
    input_csv = (COMPARE_DIR / "ga_all_levels_summary.csv")
    out_dir = (PLOTS_DIR / "superiority_proof") # reusing the same folder
    out_dir.mkdir(parents=True, exist_ok=True)

    if not input_csv.exists():
        print(f"Error: {input_csv} not found. Cannot generate alternative proof plots.")
        return

    df = pd.read_csv(input_csv)
    
    if "improvement_pct" not in df.columns:
        df["improvement_pct"] = ((df["baseline_rmse"] - df["neutro_rmse"]) / df["baseline_rmse"]) * 100

    print(f"Loaded {len(df)} records. Generating alternative proof plots...")

    # Set style
    sns.set_style("whitegrid")
    plt.rcParams.update({'font.size': 12})

    # =================================================================================
    # Plot 4: Improvement Distribution Boxplot (Per Missingness Level)
    # =================================================================================
    # This shows the SPREAD of improvement. Is it consistent?
    plt.figure(figsize=(12, 6))
    
    # Boxplot overlay
    sns.boxplot(data=df, x="missing_percent", y="improvement_pct", color="lavender", fliersize=0)
    
    # Strip plot to show individual points (regressors)
    sns.stripplot(data=df, x="missing_percent", y="improvement_pct", color="#8e44ad", alpha=0.6, jitter=0.2)
    
    plt.axhline(0, color='red', linestyle='--', linewidth=1, label="Zero Improvement")
    
    plt.xlabel("Missingness (%)")
    plt.ylabel("RMSE Improvement (%)")
    plt.title("Distribution of Performance Gains across Regressors", fontsize=14, fontweight='bold')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(out_dir / "4_improvement_distribution_boxplot.png", dpi=150)
    plt.close()
    print("Generated 4_improvement_distribution_boxplot.png")

    # =================================================================================
    # Plot 5: Paired Slope Chart (Before vs After) for Max Missingness
    # =================================================================================
    # Connect points from Baseline RMSE to Neutrosophic RMSE for the hardest level
    max_level = df["missing_percent"].max()
    subset = df[df["missing_percent"] == max_level].copy()
    
    if not subset.empty:
        # Prepare data for plotting
        # Regressor | Type | RMSE
        melted = []
        for _, row in subset.iterrows():
            melted.append({"Regressor": row["regressor"], "Type": "Baseline", "RMSE": row["baseline_rmse"]})
            melted.append({"Regressor": row["regressor"], "Type": "Neutrosophic GA", "RMSE": row["neutro_rmse"]})
        
        slope_df = pd.DataFrame(melted)
        
        plt.figure(figsize=(10, 8))
        
        # Plot lines
        for reg in subset["regressor"].unique():
            reg_data = slope_df[slope_df["Regressor"] == reg]
            base_val = reg_data[reg_data["Type"] == "Baseline"]["RMSE"].mean()
            neutro_val = reg_data[reg_data["Type"] == "Neutrosophic GA"]["RMSE"].mean()
            
            # Color: Green if improved, Red if worsened
            color = '#2ecc71' if neutro_val < base_val else '#e74c3c'
            
            plt.plot(["Baseline", "Neutrosophic GA"], [base_val, neutro_val], marker='o', color=color, alpha=0.7, linewidth=2)
            
            # Text label for regressor (on the left or right?)
            # Label on the side with lower error? Or just label outliers?
            # Let's label the left side
            # plt.text(-0.05, base_val, reg, ha='right', va='center', fontsize=8, color='gray')

        # Add points
        sns.stripplot(data=slope_df, x="Type", y="RMSE", palette=["blue", "red"], size=8, jitter=False, order=["Baseline", "Neutrosophic GA"])

        plt.title(f"Paired Change in RMSE at {max_level}% Missingness (Slope Chart)", fontsize=14, fontweight='bold')
        plt.ylabel("RMSE (Lower is Better)")
        plt.xlabel("Method")
        plt.grid(axis='y', linestyle='--', alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(out_dir / "5_paired_slope_chart.png", dpi=150)
        plt.close()
        print("Generated 5_paired_slope_chart.png")

    # =================================================================================
    # Plot 6: ECDF (Empirical Cumulative Distribution) of Error
    # =================================================================================
    # Comparing the distribution of ALL errors relative to each other.
    # Curve to the LEFT/TOP is better (higher probability of lower error).
    
    plt.figure(figsize=(10, 6))
    
    sns.ecdfplot(data=df, x="baseline_rmse", label="Baseline", color="blue", linewidth=2)
    sns.ecdfplot(data=df, x="neutro_rmse", label="Neutrosophic GA", color="red", linewidth=2)
    
    plt.xlabel("RMSE")
    plt.ylabel("Proportion of Test Cases")
    plt.title("Cumulative Distribution of RMSE (ECDF)\nTop-Left Curve = Better Performance", fontsize=14, fontweight='bold')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(out_dir / "6_ecdf_error_distribution.png", dpi=150)
    plt.close()
    print("Generated 6_ecdf_error_distribution.png")

    print(f"\nAll alternative proof plots saved to {out_dir}/")

if __name__ == "__main__":
    main()
