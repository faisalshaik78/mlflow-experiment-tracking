"""Run 4 ML experiments, log everything to MLflow, register the best model.

python -m src.experiments
mlflow ui --backend-store-uri sqlite:///mlflow.db     # compare runs at http://127.0.0.1:5000
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow.tracking import MlflowClient
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, classification_report,
                             f1_score, precision_score, recall_score)
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.load_data import load_dataframe

TRACKING_URI = "sqlite:///mlflow.db"
EXPERIMENT = "wine-classification"
MODEL_NAME = "wine-best-model"
SEED = 42

EXPERIMENTS = {
    "logreg": (make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1000)),
               {"model": "LogisticRegression", "C": 1.0, "max_iter": 1000}),
    "random_forest": (RandomForestClassifier(n_estimators=200, max_depth=6, random_state=SEED),
                      {"model": "RandomForest", "n_estimators": 200, "max_depth": 6}),
    "gradient_boosting": (GradientBoostingClassifier(n_estimators=150, learning_rate=0.1, random_state=SEED),
                          {"model": "GradientBoosting", "n_estimators": 150, "learning_rate": 0.1}),
    "svc_rbf": (make_pipeline(StandardScaler(), SVC(C=2.0, kernel="rbf", random_state=SEED)),
                {"model": "SVC", "C": 2.0, "kernel": "rbf"}),
}


def log_model(model, name="model"):
    try:                      # MLflow 3.x
        mlflow.sklearn.log_model(model, name=name, serialization_format="cloudpickle")
    except TypeError:         # MLflow 2.x
        mlflow.sklearn.log_model(model, artifact_path=name, serialization_format="cloudpickle")


def main():
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT)
    Path("results").mkdir(exist_ok=True)

    df = load_dataframe()
    X, y = df.drop(columns="target"), df["target"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, stratify=y, random_state=SEED)

    rows = []
    for run_name, (model, params) in EXPERIMENTS.items():
        with mlflow.start_run(run_name=run_name) as run:
            mlflow.log_params({**params, "test_size": 0.25, "seed": SEED, "n_features": X.shape[1]})
            cv = cross_val_score(model, X_tr, y_tr, cv=5, scoring="f1_macro")
            model.fit(X_tr, y_tr)
            pred = model.predict(X_te)
            metrics = {
                "accuracy": accuracy_score(y_te, pred),
                "f1_macro": f1_score(y_te, pred, average="macro"),
                "precision_macro": precision_score(y_te, pred, average="macro"),
                "recall_macro": recall_score(y_te, pred, average="macro"),
                "cv_f1_mean": cv.mean(),
                "cv_f1_std": cv.std(),
            }
            mlflow.log_metrics(metrics)

            fig, ax = plt.subplots(figsize=(5, 4))
            ConfusionMatrixDisplay.from_predictions(y_te, pred, ax=ax, colorbar=False)
            ax.set_title(f"Confusion matrix: {run_name}")
            mlflow.log_figure(fig, "confusion_matrix.png")
            plt.close(fig)
            mlflow.log_text(classification_report(y_te, pred), "classification_report.txt")
            mlflow.log_artifact("data/sample_dataset.csv", artifact_path="data")
            log_model(model)

            rows.append({"run_name": run_name, "run_id": run.info.run_id, **params, **metrics})
            print(f"{run_name:18s} acc={metrics['accuracy']:.3f}  f1={metrics['f1_macro']:.3f}  cv_f1={metrics['cv_f1_mean']:.3f}")

    res = pd.DataFrame(rows).sort_values("cv_f1_mean", ascending=False)  # select on CV, not the test set
    res.to_csv("results/week1_results.csv", index=False)

    best = res.iloc[0]
    client = MlflowClient()
    mv = mlflow.register_model(f"runs:/{best.run_id}/model", MODEL_NAME)
    client.set_registered_model_alias(MODEL_NAME, "champion", mv.version)
    client.set_model_version_tag(MODEL_NAME, mv.version, "source_run", best.run_name)
    Path("results/best_model.json").write_text(json.dumps(
        {"registered_model": MODEL_NAME, "version": mv.version, "alias": "champion",
         "run_name": best.run_name, "run_id": best.run_id, "cv_f1_mean": float(best.cv_f1_mean), "test_f1_macro": float(best.f1_macro)}, indent=2))
    print(f"\nBest by CV F1: {best.run_name} (cv_f1={best.cv_f1_mean:.3f}, test_f1={best.f1_macro:.3f}) -> registered '{MODEL_NAME}' v{mv.version} @champion")


if __name__ == "__main__":
    main()
