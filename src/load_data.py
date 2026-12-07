"""Load the sklearn Wine dataset with pandas, inspect it, save data/sample_dataset.csv."""
from pathlib import Path

import pandas as pd
from sklearn.datasets import load_wine

CSV = Path("data/sample_dataset.csv")


def load_dataframe() -> pd.DataFrame:
    if CSV.exists():
        return pd.read_csv(CSV)
    CSV.parent.mkdir(exist_ok=True)
    df = load_wine(as_frame=True).frame  # features + 'target'
    df.to_csv(CSV, index=False)
    return df


if __name__ == "__main__":
    df = load_dataframe()
    print(f"Rows: {df.shape[0]} | Columns: {df.shape[1]}")
    print("\nDtypes:\n", df.dtypes)
    print("\nPreview (first 5 rows):\n", df.head())
    print("\nClass balance:\n", df["target"].value_counts().sort_index())
    print(f"\nSaved/loaded: {CSV}")
