"""Ingestion: raw CSV -> validation -> stratified train/val/test -> data/processed/.

python -m src.ingest [--csv data/sample_dataset.csv --target target]
Swap --csv/--target to run the same pipeline on any tabular classification dataset.
"""
import argparse
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.model_selection import train_test_split

from src.load_data import load_dataframe
from src.preprocess import build_preprocessor

SEED = 42
OUT = Path("data/processed")


def validate(df: pd.DataFrame, target: str) -> dict:
    if target not in df.columns:
        raise ValueError(f"target column '{target}' missing")
    feats = df.drop(columns=target)
    non_numeric = [c for c in feats.columns if not pd.api.types.is_numeric_dtype(feats[c])]
    if non_numeric:
        raise ValueError(f"non-numeric feature columns (encode them first): {non_numeric}")
    if df[target].nunique() < 2:
        raise ValueError("target has fewer than 2 classes")
    q1, q3 = feats.quantile(0.25), feats.quantile(0.75)
    iqr = q3 - q1
    outliers = ((feats < q1 - 1.5 * iqr) | (feats > q3 + 1.5 * iqr)).sum()
    return {
        "rows": int(len(df)),
        "n_features": int(feats.shape[1]),
        "missing_cells": int(df.isna().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "constant_columns": [c for c in feats.columns if feats[c].nunique() <= 1],
        "iqr_outlier_cells": int(outliers.sum()),
        "outliers_by_column": {k: int(v) for k, v in outliers.items() if v > 0},
        "class_counts": {str(k): int(v) for k, v in df[target].value_counts().sort_index().items()},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=None)
    ap.add_argument("--target", default="target")
    a = ap.parse_args()

    df = pd.read_csv(a.csv) if a.csv else load_dataframe()
    report = validate(df, a.target)
    df = df.drop_duplicates().reset_index(drop=True)
    report["rows_after_dedup"] = int(len(df))

    X, y = df.drop(columns=a.target), df[a.target]
    X_tr, X_tmp, y_tr, y_tmp = train_test_split(X, y, test_size=0.30, stratify=y, random_state=SEED)
    X_va, X_te, y_va, y_te = train_test_split(X_tmp, y_tmp, test_size=0.50, stratify=y_tmp, random_state=SEED)

    OUT.mkdir(parents=True, exist_ok=True)
    for name, (Xs, ys) in {"train": (X_tr, y_tr), "val": (X_va, y_va), "test": (X_te, y_te)}.items():
        pd.concat([Xs, ys], axis=1).to_csv(OUT / f"{name}.csv", index=False)
    report["split_sizes"] = {"train": len(X_tr), "val": len(X_va), "test": len(X_te)}

    prep = build_preprocessor().fit(X_tr)       # fit on train only
    joblib.dump({"preprocessor": prep, "features": list(X.columns), "target": a.target}, OUT / "preprocessor.joblib")

    Path("results").mkdir(exist_ok=True)
    Path("results/data_quality.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
