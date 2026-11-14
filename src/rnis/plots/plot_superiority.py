
from rnis.paths import COMPARE_DIR, PLOTS_DIR
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from pathlib import Path
from math import pi

def main():
    # Setup paths
    input_csv = (COMPARE_DIR / "ga_all_levels_summary.csv")
    out_dir = (PLOTS_DIR / "superiority_proof")
    out_dir.mkdir(parents=True, exist_ok=True)

    if not input_csv.exists():
        print(f"Error: {input_csv} not found. Cannot generate superiority plots.")
        return

    df = pd.read_csv(input_csv)
    
    # Ensure improvement_pct is present
    if "improvement_pct" not in df.columns:
        df["improvement_pct"] = ((df["baseline_rmse"] - df["neutro_rmse"]) / df["baseline_rmse"]) * 100

    print(f"Loaded {len(df)} records. Generating proof plots...")

    # Set style
    sns.set_style("whitegrid")
    plt.rcParams.update({'font.size': 12})

    # =================================================================================
    # Plot 1: Win/Loss Counter (How often does GA beat Baseline?)
    # =================================================================================
    df["win"] = df["neutro_rmse"] < df["baseline_rmse"]
    win_counts = df["win"].value_counts().rename({True: "Neutrosophic Wins", False: "Baseline Wins"})
    
    plt.figure(figsize=(8, 6))
    colors = ['#2ecc71', '#e74c3c'] if True in win_counts.index else ['#e74c3c'] # Green for Win
    
    ax = win_counts.plot(kind='bar', color=['#2ecc71', '#95a5a6'], rot=0, width=0.6)
    plt.title("Head-to-Head: Neutrosophic GA vs Classical Baseline", fontsize=14, fontweight='bold')
    plt.ylabel("Number of Test Cases (Regressor × Missing Level)")
    plt.grid(axis='y', alpha=0.3)
    
    # Annotate
    for p in ax.patches:
        ax.annotate(str(p.get_height()), (p.get_x() + p.get_width() / 2., p.get_height()),
                    ha='center', va='center', xytext=(0, 10), textcoords='offset points', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(out_dir / "1_win_loss_count.png", dpi=150)
    plt.close()
    print("Generated 1_win_loss_count.png")

    # =================================================================================
    # Plot 2: Relative Improvement Trend (Average % gain across all regressors)
    # =================================================================================
    avg_improvement = df.groupby("missing_percent")["improvement_pct"].mean().reset_index()
    
    plt.figure(figsize=(10, 6))
    sns.lineplot(data=avg_improvement, x="missing_percent", y="improvement_pct", 
                 marker='o', markersize=10, linewidth=3, color='#8e44ad')
    
    # Fill area under curve
    plt.fill_between(avg_improvement["missing_percent"], avg_improvement["improvement_pct"], alpha=0.2, color='#8e44ad')
    
    plt.axhline(0, color='black', linestyle='--', linewidth=1)
    plt.xlabel("Missingness (%)")
    plt.ylabel("Average RMSE Improvement (%)")
    plt.title("Performance Gain: Neutrosophic GA Improvement Trend", fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3)
    
    # Annotate max gain
    max_gain_idx = avg_improvement["improvement_pct"].idxmax()
    max_gain = avg_improvement.iloc[max_gain_idx]
    plt.annotate(f"Peak Gain: +{max_gain['improvement_pct']:.1f}%", 
                 (max_gain['missing_percent'], max_gain['improvement_pct']),
                 xytext=(0, 15), textcoords='offset points', ha='center', fontweight='bold', color='#8e44ad')

    plt.tight_layout()
    plt.savefig(out_dir / "2_improvement_trend.png", dpi=150)
    plt.close()
    print("Generated 2_improvement_trend.png")

    # =================================================================================
    # Plot 3: Radar/Spider Chart (Holistic comparison for the HARDEST case)
    # =================================================================================
    # We take the average metrics at the highest missingness level (e.g. 70%) or the specified max level
    max_missing = df["missing_percent"].max()
    subset = df[df["missing_percent"] == max_missing]
    
    if not subset.empty:
        # Compute averages across all regressors at this level
        metrics_labels = ['RMSE (Normalized)', 'MAE (Normalized)', 'R² Score']
        
        # Determine average raw values
        avg_base_rmse = subset["baseline_rmse"].mean()
        avg_neutro_rmse = subset["neutro_rmse"].mean()
        
        avg_base_mae = subset["baseline_mae"].mean()
        avg_neutro_mae = subset["neutro_mae"].mean()
        
        avg_base_r2 = subset["baseline_r2"].mean()
        avg_neutro_r2 = subset["neutro_r2"].mean()
        
        # Normalize for radar chart (Scale 0-1 where 1 is "Better")
        # For RMSE/MAE: Lower is better. We invert relative to max.
        max_rmse = max(avg_base_rmse, avg_neutro_rmse)
        max_mae = max(avg_base_mae, avg_neutro_mae)
        
        # Prevent div/0
        max_rmse = max_rmse if max_rmse > 0 else 1.0
        max_mae = max_mae if max_mae > 0 else 1.0
        
        # Score calculation (Higher is better)
        # RMSE Score: 1 - (val / max) -> Minimal RMSE gets close to 1? 
        # Actually standard practice: Min/Val. But let's simplify: 
        # We plot "Performance Score".
        # Let's use simple normalization: 
        # Base RMSE Norm = 1 - (Base / (Base+Neutro)) ? No.
        # Let's use: (Max - Val) / Max -> 0 is bad (Max error), near 1 is 0 error.
        # But this depends on what 'Max' is. Let's assume Max is the worst of the two.
        
        def normalize_error(val, worst):
            return 1.0 - (val / (worst * 1.2)) # Give some headroom
            
        worst_rmse = max(avg_base_rmse, avg_neutro_rmse)
        worst_mae = max(avg_base_mae, avg_neutro_mae)
        
        # R2 is already higher is better. But can be negative. 
        # Let's sigmoid it or just clip 0-1 if we are sure it's good. 
        # Safer: Just plot raw R2 if positive?
        # Let's map R2 (which can be -inf) to [0,1]. 
        # Assuming R2 in [0, 1] for visual simplicity (clipping negatives to 0).
        def norm_r2(val):
            return max(0.0, min(1.0, val))

        values_base = [
            normalize_error(avg_base_rmse, worst_rmse),
            normalize_error(avg_base_mae, worst_mae),
            norm_r2(avg_base_r2)
        ]
        
        values_neutro = [
            normalize_error(avg_neutro_rmse, worst_rmse),
            normalize_error(avg_neutro_mae, worst_mae),
            norm_r2(avg_neutro_r2)
        ]
        
        # Radar Chart Construction
        angles = [n / float(len(metrics_labels)) * 2 * pi for n in range(len(metrics_labels))]
        angles += angles[:1]
        
        values_base += values_base[:1]
        values_neutro += values_neutro[:1]
        
        fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))
        
        # Draw one axe per variable + labels
        plt.xticks(angles[:-1], metrics_labels, color='grey', size=12)
        
        # Plot Baseline
        ax.plot(angles, values_base, linewidth=2, linestyle='dashed', color='blue', label='Baseline (Avg)')
        ax.fill(angles, values_base, 'blue', alpha=0.1)
        
        # Plot Neutrosophic
        ax.plot(angles, values_neutro, linewidth=3, linestyle='solid', color='red', label='Neutrosophic GA (Avg)')
        ax.fill(angles, values_neutro, 'red', alpha=0.25)
        
        plt.title(f"Holistic Performance Profile (Avg at {max_missing}% Missingness)\nOuter Edge = Better", size=15, y=1.1)
        plt.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1))
        
        plt.tight_layout()
        plt.savefig(out_dir / "3_performance_radar.png", dpi=150)
        plt.close()
        print("Generated 3_performance_radar.png")

    print(f"\nAll proof plots saved to {out_dir}/")

if __name__ == "__main__":
    main()
