# MLflow Experiment Tracking Platform

Tracks 4 ML experiments on the Wine dataset with MLflow: parameters, metrics and artifacts are logged, runs are compared in the MLflow UI, and the best model is registered in the Model Registry.

## Setup
Run these commands from the repository root in PowerShell:
```bash
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m mlflow ui --backend-store-uri sqlite:///mlflow.db     # http://127.0.0.1:5000
```
For macOS/Linux, activate the environment with `source .venv/bin/activate`.

## Run
```bash
python -m src.load_data       # load + inspect data, writes data/sample_dataset.csv
python -m src.experiments     # 4 runs logged, best model registered as 'wine-best-model' @champion
python -m src.predict         # load the registered champion and predict
```
Open http://127.0.0.1:5000 → experiment `wine-classification` → tick all runs → **Compare**.

## Week 3: ingestion, baseline, benchmark
```bash
python -m src.ingest      # validate raw CSV, stratified 70/15/15 split, fit preprocessor on train -> data/processed/
python -m src.baseline    # dummy floors + LogReg baseline, 5x3 CV, MLflow logging -> reports/baseline_report.md
```
Reuse on your own data: `python -m src.ingest --csv path/to.csv --target label_column`.
Report: `reports/baseline_report.md`. Data checks: `results/data_quality.json`.

## Folder structure
```
data/sample_dataset.csv   Wine dataset (178 rows, 13 features + target)
src/load_data.py          loads CSV with pandas, prints shape/dtypes/preview
src/experiments.py        trains 4 models, logs to MLflow, registers the best
src/predict.py            loads models:/wine-best-model@champion
src/preprocess.py         shared impute + scale pipeline (fit on train only)
src/ingest.py             validation, split, preprocessor artifact
src/baseline.py           baseline, benchmark protocol, report generator
reports/                  baseline_report.md + confusion matrix
results/week1_results.csv metrics for every run, sorted by CV F1
results/best_model.json   which run was registered
mlflow.db, mlruns/        MLflow backend store + artifacts (git-ignored)
```

## Data flow
```
 sklearn Wine -> data/sample_dataset.csv -> pandas DataFrame
                                                 |
                                   train/test split (75/25, stratified)
                                                 |
        +---------------+----------------+-------+--------+
        | LogisticReg   | RandomForest   | GradBoosting    | SVC
        +-------+-------+--------+-------+--------+--------+
                | each = one MLflow run
                v
   log_params | log_metrics | log_artifacts (confusion matrix, report, data, model)
                v
   SQLite backend store (runs, params, metrics)  +  mlruns/ artifact store
                v
   MLflow UI: compare runs  ->  best by CV F1  ->  Model Registry (alias: champion)
                v
   src/predict.py loads models:/wine-best-model@champion
```

## ML experiment lifecycle (core concept)
1. **Tracking:** every run records parameters, metrics, tags, source.
2. **Artifacts:** files per run: plots, reports, datasets, serialized model.
3. **Model registry:** versioned models with aliases; the best run becomes `champion`.

## Week 1 output
Four runs were logged and compared in the MLflow UI; the best by cross-validated macro-F1 was registered as `wine-best-model`. Metrics are in `results/week1_results.csv`. The loaded dataset has 178 rows and 14 columns. This works as an end-to-end tracking baseline for later weeks.
