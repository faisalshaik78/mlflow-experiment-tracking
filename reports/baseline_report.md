# Baseline Report: Wine Classification

## 1. Data ingestion and validation
- Source: `data/sample_dataset.csv` (178 rows, 13 numeric features, 3 classes).
- Checks: missing cells = 0, duplicate rows = 0, constant columns = 0,
  IQR outlier cells = 21 (kept: genuine measurements, not errors).
- Class counts: {'0': 59, '1': 71, '2': 48}. Mildly imbalanced, so splits are stratified and macro-F1 is the primary metric.
- Splits (stratified, seed 42): train 124 / val 27 / test 27.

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
| majority_class (floor) | 0.192 ± 0.002 | 0.180 | 0.193 [0.121, 0.248] | 0.407 |
| stratified_random (floor) | 0.287 ± 0.091 | 0.320 | 0.336 [0.170, 0.503] | 0.370 |
| logreg_baseline | 0.983 ± 0.020 | 0.965 | 1.000 [1.000, 1.000] | 1.000 |

Baseline = StandardScaler + Logistic Regression (C=1.0). It beats the majority floor (0.193) and
the random floor (0.336) by a wide margin.

Per-class report (test):
```
              precision    recall  f1-score   support

           0      1.000     1.000     1.000         9
           1      1.000     1.000     1.000        11
           2      1.000     1.000     1.000         7

    accuracy                          1.000        27
   macro avg      1.000     1.000     1.000        27
weighted avg      1.000     1.000     1.000        27
```
Confusion matrix: `reports/baseline_confusion_matrix.png`.

## 5. Limitations
- The test split has only 27 rows, so a single sample moves the score. A perfect test score gives a degenerate bootstrap CI
  (all resamples are perfect), so that interval understates real uncertainty. **Trust the CV mean ± sd** (0.983 ± 0.020) over the test number.
- Wine is a small, clean benchmark. Strong baseline scores leave little headroom, so gaps between models will be small.
- Selection uses CV and validation only. The test set stays untouched until the final model.

## 6. Next steps (Weeks 4-6)
Tune regularisation, compare tree/SVM models against this benchmark, add feature importance, and log every run to MLflow
(the `wine-baseline` experiment holds these runs).
