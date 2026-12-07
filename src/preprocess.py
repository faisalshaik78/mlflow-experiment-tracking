"""Shared preprocessing: one definition used by ingestion, baseline and later models."""
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def build_preprocessor() -> Pipeline:
    """Median-impute then standardise. Always fit on TRAIN only (no leakage)."""
    return Pipeline([("impute", SimpleImputer(strategy="median")),
                     ("scale", StandardScaler())])
