
from rnis.paths import COMPARE_DIR
import pandas as pd
from pathlib import Path

def main():
    # Input file (aggregated summary from previous step)
    input_path = COMPARE_DIR / "ga_all_levels_summary.csv"
    output_path = (COMPARE_DIR / "regressor_rankings.csv")
    
    if not input_path.exists():
        print(f"Error: {input_path} not found.")
        return

    print(f"Reading {input_path}...")
    try:
        df = pd.read_csv(input_path)
    except Exception as e:
        print(f"Error reading {input_path}: {e}")
        return

    if "neutro_rmse_full" not in df.columns and "neutro_rmse" in df.columns:
        df["neutro_rmse_full"] = df["neutro_rmse"]
    if "seed" in df.columns:
        df = df.groupby(["missing_percent", "regressor"], as_index=False).mean(numeric_only=True)

    # Columns of interest
    cols_to_keep = [
        'missing_percent', 'rank', 'regressor', 
        'neutro_rmse_full', 'baseline_rmse', 
        'improvement_pct'
    ]

    ranked_dfs = []

    if 'missing_percent' not in df.columns:
        print("Error: 'missing_percent' column not found in input CSV.")
        return

    levels = sorted(df['missing_percent'].unique())

    for level in levels:
        sub_df = df[df['missing_percent'] == level].copy()
        
        if 'neutro_rmse_full' in sub_df.columns:
            sub_df = sub_df.sort_values(by='neutro_rmse_full', ascending=True)
        else:
            print(f"Warning: 'neutro_rmse_full' not found for level {level}")
            continue
        
        # Add rank column (1 = Best)
        sub_df['rank'] = range(1, len(sub_df) + 1)
        
        # Reorder columns
        # Ensure regex columns exist
        for c in cols_to_keep:
            if c not in sub_df.columns:
                sub_df[c] = None # Should not happen given we created 'rank'
        
        ranked_dfs.append(sub_df[cols_to_keep])

    # Concatenate all levels
    if ranked_dfs:
        final_df = pd.concat(ranked_dfs, ignore_index=True)

        # Save to CSV
        output_path.parent.mkdir(parents=True, exist_ok=True)
        final_df.to_csv(output_path, index=False)
        print(f"Ranking saved to {output_path}")
        print("\nTop 3 Regressors per Level:")
        print(final_df[final_df['rank'] <= 3].to_string(index=False))
    else:
        print("No ranking data generated.")

if __name__ == "__main__":
    main()
