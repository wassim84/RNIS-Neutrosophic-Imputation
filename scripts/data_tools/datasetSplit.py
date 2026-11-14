from sklearn.model_selection import train_test_split
import pandas as pd
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parents[2] / "data"

df = pd.read_csv(DATA_DIR / "Life_Style_Data_numeric.csv")

df_10, _ = train_test_split(df, test_size=0.99, random_state=42)

df_10.to_csv(DATA_DIR / "Life_Style_Data_1_percent.csv", index=False)
