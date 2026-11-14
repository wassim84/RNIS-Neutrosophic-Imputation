import sys
from rnis.core.db_utils import DatabaseHandler
from rnis.paths import CONFIGS_DIR

def verify():
    print("Verifying Database Content...")
    try:
        db = DatabaseHandler(str(CONFIGS_DIR / "test_config.json"))
        if not db.connect():
            print("FAILED: Could not connect to DB.")
            return

        cursor = db.cursor
        
        # Check imputation_results
        cursor.execute("SELECT COUNT(*), COUNT(DISTINCT missing_percent) FROM imputation_results")
        res1 = cursor.fetchone()
        count1, miss1 = res1
        print(f"imputation_results: {count1} rows, {miss1} missing levels")
        
        # Check ga_optimization_summary
        cursor.execute("SELECT COUNT(*), AVG(improvement_pct) FROM ga_optimization_summary")
        res2 = cursor.fetchone()
        count2, avg_imp = res2
        print(f"ga_optimization_summary: {count2} rows, Avg Improvement: {avg_imp}")
        
        # Basic validation
        if count1 > 0:
            print("SUCCESS: imputation_results has data.")
        else:
            print("FAILURE: imputation_results is EMPTY.")
            
        if count2 > 0:
            print("SUCCESS: ga_optimization_summary has data.")
        else:
            print("WARNING: ga_optimization_summary is EMPTY (might be expected if GA didn't run or fail).")
            
        db.close()
    except Exception as e:
        print(f"Verification FAILED with error: {e}")

if __name__ == "__main__":
    verify()
