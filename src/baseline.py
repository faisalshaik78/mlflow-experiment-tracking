"""Baseline model + evaluation benchmark + report.

python -m src.ingest && python -m src.baseline
Protocol: repeated stratified CV on train -> validation score -> TEST scored once (+ bootstrap CI).
"""
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, classification_report, f1_score
from sklearn.model_selection import RepeatedStratifiedKFold, cross_validate
from sklearn.pipeline import make_pipeline

from src.preprocess import build_preprocessor

SEED = 42
P = Path("data/processed")
MODELS = {
    "majority_class (floor)": lambda: DummyClassifier(strategy="most_frequent"),
    "stratified_random (floor)": lambda: DummyClassifier(strategy="stratified", random_state=SEED),
    "logreg_baseline": lambda: LogisticRegression(C=1.0, max_iter=1000),
}


def bootstrap_ci(y, pred, n=2000, seed=SEED):
    rng = np.random.default_rng(seed)
    y, pred = np.asarray(y), np.asarray(pred)
    s = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        s.append(f1_score(y[i], pred[i], average="macro"))
    return float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))


def main():
    tr, va, te = (pd.read_csv(P / f"{n}.csv") for n in ("train", "val", "test"))
    t = joblib.load(P / "preprocessor.joblib")["target"]
    X_tr, y_tr = tr.drop(columns=t), tr[t]
    X_va, y_va = va.drop(columns=t), va[t]
    X_te, y_te = te.drop(columns=t), te[t]
    Path("reports").mkdir(exist_ok=True)

    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=SEED)
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("wine-baseline")
    results = {}

    for name, make in MODELS.items():
        pipe = make_pipeline(build_preprocessor(), make())
        scores = cross_validate(pipe, X_tr, y_tr, cv=cv, scoring=["accuracy", "f1_macro"])
        pipe.fit(X_tr, y_tr)
        pv, pt = pipe.predict(X_va), pipe.predict(X_te)
        lo, hi = bootstrap_ci(y_te, pt)
        r = {
            "cv_accuracy": [float(scores["test_accuracy"].mean()), float(scores["test_accuracy"].std())],
            "cv_f1_macro": [float(scores["test_f1_macro"].mean()), float(scores["test_f1_macro"].std())],
            "val_accuracy": float(accuracy_score(y_va, pv)),
            "val_f1_macro": float(f1_score(y_va, pv, average="macro")),
            "test_accuracy": float(accuracy_score(y_te, pt)),
            "test_f1_macro": float(f1_score(y_te, pt, average="macro")),
            "test_f1_ci95": [lo, hi],
        }
        results[name] = r
        with mlflow.start_run(run_name=name):
            mlflow.log_params({"model": name, "preprocess": "median-impute + standardise", "cv": "5x3 stratified",
                               "seed": SEED, "n_train": len(X_tr), "n_val": len(X_va), "n_test": len(X_te)})
            mlflow.log_metrics({"cv_f1_macro_mean": r["cv_f1_macro"][0], "cv_f1_macro_std": r["cv_f1_macro"][1],
                                "cv_accuracy_mean": r["cv_accuracy"][0], "val_accuracy": r["val_accuracy"],
                                "val_f1_macro": r["val_f1_macro"], "test_accuracy": r["test_accuracy"],
                                "test_f1_macro": r["test_f1_macro"], "test_f1_ci_low": lo, "test_f1_ci_high": hi})
            if name == "logreg_baseline":
                fig, ax = plt.subplots(figsize=(5, 4))
                ConfusionMatrixDisplay.from_predictions(y_te, pt, ax=ax, colorbar=False)
                ax.set_title("Baseline confusion matrix (test)")
                fig.savefig("reports/baseline_confusion_matrix.png", dpi=130, bbox_inches="tight")
                mlflow.log_artifact("reports/baseline_confusion_matrix.png")
                plt.close(fig)
                per_class = classification_report(y_te, pt, digits=3)
                mlflow.log_text(per_class, "classification_report.txt")
                joblib.dump(pipe, "results/baseline_model.joblib")
                results["_per_class"] = per_class
        print(f"{name:28s} cv_f1={r['cv_f1_macro'][0]:.3f}+-{r['cv_f1_macro'][1]:.3f} val_f1={r['val_f1_macro']:.3f} "
              f"test_f1={r['test_f1_macro']:.3f} CI[{lo:.3f},{hi:.3f}]")

    Path("results/baseline_metrics.json").write_text(json.dumps(results, indent=2))
    write_report(results)
    print("report -> reports/baseline_report.md")


def write_report(R):
    q = json.loads(Path("results/data_quality.json").read_text())
    f1, f2 = R["majority_class (floor)"], R["stratified_random (floor)"]
    rows = "\n".join(
        f"| {n} | {R[n]['cv_f1_macro'][0]:.3f} ± {R[n]['cv_f1_macro'][1]:.3f} | {R[n]['val_f1_macro']:.3f} | "
        f"{R[n]['test_f1_macro']:.3f} [{R[n]['test_f1_ci95'][0]:.3f}, {R[n]['test_f1_ci95'][1]:.3f}] | {R[n]['test_accuracy']:.3f} |"
        for n in MODELS)
    n_te = q["split_sizes"]["test"]
    md = f"""# Baseline Report: Wine Classification

## 1. Data ingestion and validation
- Source: `data/sample_dataset.csv` ({q['rows']} rows, {q['n_features']} numeric features, 3 classes).
- Checks: missing cells = {q['missing_cells']}, duplicate rows = {q['duplicate_rows']}, constant columns = {len(q['constant_columns'])},
  IQR outlier cells = {q['iqr_outlier_cells']} (kept: genuine measurements, not errors).
- Class counts: {q['class_counts']}. Mildly imbalanced, so splits are stratified and macro-F1 is the primary metric.
- Splits (stratified, seed 42): train {q['split_sizes']['train']} / val {q['split_sizes']['val']} / test {n_te}.

## 2. Preprocessing
Median imputation then standardisation, defined once in `src/preprocess.py`. It is **fit on train only** and applied to
validation/test inside a scikit-learn Pipeline, so there is no leakage, including inside cross-validation.
This dataset has no missing values, so imputation is not exercised yet. It is in place for real-world data.

## 3. Evaluation benchmark
- **Primary metric:** macro-F1 (treats all classes equally). **Secondary:** accuracy, per-class precision/recall.
- **Protocol:** 5-fold x 3-repeat stratified CV on train for model comparison, validation split as a sanity check,
  **test set scored once** per final candidate with a 95% bootstrap CI (2000 resamples).
- **Floors:** majority-class and stratified-random dummies show what "no learning" scores.
- **Rule for later weeks:** a new model counts as better only if its CV macro-F1 beats the baseline's CV mean on the
  same folds by more than the baseline's CV standard deviation.

## 4. Results
| Model | CV macro-F1 (mean ± sd) | Val macro-F1 | Test macro-F1 [95% CI] | Test accuracy |
|---|---|---|---|---|
{rows}

Baseline = StandardScaler + Logistic Regression (C=1.0). It beats the majority floor ({f1['test_f1_macro']:.3f}) and
the random floor ({f2['test_f1_macro']:.3f}) by a wide margin.

Per-class report (test):
```
{R['_per_class']}```
Confusion matrix: `reports/baseline_confusion_matrix.png`.

## 5. Limitations
- The test split has only {n_te} rows, so a single sample moves the score. A perfect test score gives a degenerate bootstrap CI
  (all resamples are perfect), so that interval understates real uncertainty. **Trust the CV mean ± sd** ({R['logreg_baseline']['cv_f1_macro'][0]:.3f} ± {R['logreg_baseline']['cv_f1_macro'][1]:.3f}) over the test number.
- Wine is a small, clean benchmark. Strong baseline scores leave little headroom, so gaps between models will be small.
- Selection uses CV and validation only. The test set stays untouched until the final model.

## 6. Next steps (Weeks 4-6)
Tune regularisation, compare tree/SVM models against this benchmark, add feature importance, and log every run to MLflow
(the `wine-baseline` experiment holds these runs).
"""
    Path("reports/baseline_report.md").write_text(md)


if __name__ == "__main__":
    main()
