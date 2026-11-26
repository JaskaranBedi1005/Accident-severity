# Accident Severity Prediction Using Machine Learning

Predicts **Slight / Serious / Fatal injury** using a Random Forest and a Streamlit app.
Thapar Institute: Jaskaran Bedi (1024170097), Abhijay Nagal (1024170013).

## Improved model

The improved Balanced model reaches **83.1% mean accuracy** and **0.496 macro F1** in the internal five-fold evaluation.
On the fixed 1,643-row holdout, it reaches **83.9% accuracy**, compared with **78.3%** for the published original validation model.
The app defaults to Balanced. Safety-first remains available to find more severe cases.

Changes:

- Gentler class weights: square root of inverse class frequency, fitted from each training partition only.
- More features considered at each tree split (`max_features=0.5`) and smaller leaves (`min_samples_leaf=3`).
- Balanced decision rules maximise macro F1 while targeting at least 82% accuracy on **training OOF predictions** and at least 10% recall for each minority class. These are training constraints, not promises about new data.
- Decision rules are fitted inside each outer training fold. Outcome/casualty columns and record IDs remain excluded.
- Same 11 app inputs, 13 selected + 6 engineered features, 300 trees, maximum depth 25.

## Measured results

### Fixed holdout: 1,643 records, including 17 fatal records

Model settings and new decision rules were selected using the other 6,567 records. The holdout was excluded from this selection.
All rows below score the same holdout; original estimators are refitted on the development partition, not evaluated using an all-data model.

| Balanced model | Accuracy | Macro F1 | Serious recall | Fatal recall |
|---|---:|---:|---:|---:|
| Published original validation setting | 78.3% | 0.447 | 38.6% | 11.8% |
| Original RF, rules retuned with the current inner-CV procedure | 82.1% | 0.450 | 29.5% | 17.6% |
| **Improved RF** | **83.9%** | **0.456** | **28.6%** | **11.8%** |

### Internal grouped five-fold evaluation

Both RF variants below use the same outer folds and three-fold training-only OOF predictions for decision-rule fitting.
Accuracy and macro F1 are averages over the five outer folds.

| Model / mode | Accuracy | Macro F1 | Serious recall | Fatal recall |
|---|---:|---:|---:|---:|
| Original RF / Balanced, current evaluation | 77.6% | 0.470 | 33.8% | 31.7% |
| **Improved RF / Balanced** | **83.1%** | **0.496** | **25.6%** | **32.1%** |
| Improved RF / Safety-first | 61.9% | 0.393 | 52.3% | 63.5% |

The repository previously reported 79.7% accuracy and 0.476 macro F1 using its earlier evaluation procedure. That figure is retained in the original notebooks for reference; the matched comparison above uses one consistent procedure.

**Tradeoff:** the higher-accuracy Balanced setting catches fewer Serious cases. Safety-first catches more Serious/Fatal cases and produces more false alarms. An always-Slight classifier scores about 86% accuracy but detects neither severe class, so accuracy alone is insufficient.

**Evaluation limits:** RF settings were chosen on development data, so the five-fold summary is an internal estimate with nested decision-rule fitting, **not fully nested hyperparameter selection**. The fixed holdout is the separate check for this update. There are only 82 labelled fatal records, and fatal recall varies substantially between folds. `test.csv` has no labels, so no test-set accuracy is claimed. Accident groups are inferred from consecutive matching accident fields because no verified accident ID is supplied. Independent real-world testing is still needed.

Exact means, standard deviations, fold scores, dataset/model hashes, decision rules and promotion checks are in [`outputs/model_improvement_report.json`](outputs/model_improvement_report.json).

## Run the app

Use Python 3.13. The package pins match the environment used to train the improved model.

```powershell
py -3.13 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m streamlit run app.py
```

After completing setup, Windows users can double-click `Run_Accident_Severity.bat` in the repository folder.
The public app at https://accident-severity-tiet.streamlit.app/ uses the model and package pins committed to its connected GitHub branch.

## Reproduce the update

```powershell
.venv\Scripts\python scripts/train_improved.py
# Replace the saved model only if every comparison check passes:
.venv\Scripts\python scripts/train_improved.py --promote

.venv\Scripts\python -m pip install pytest==9.2.0
.venv\Scripts\python -m pytest tests -q
```

Training preserves a rollback copy at `models/original_model.joblib`, stages candidate artifacts under ignored `.training/`, and writes a full comparison report. Promotion requires improved holdout and CV accuracy, no lower macro F1, and nonzero holdout recall for both minority classes. The selected estimator is retrained on all 8,210 labelled records only after evaluation. Deployment decision rules are fitted from all-data OOF predictions and are never used to score the outer evaluation folds.

The original notebooks remain historical experiments. Running their final save cell will restore the original model. Use `scripts/train_improved.py --promote` to reproduce the improved bundle afterward.

## Project files

```text
app.py                              Streamlit app
data/train.csv                      8,210 labelled records
data/test.csv                       4,106 unlabelled records
src/features.py                     Shared cleaning and feature engineering
src/model_utils.py                  Class-score rules and constrained rule search
scripts/train_improved.py           Reproducible training and evaluation
models/best_model.joblib             Improved model used by the app
models/original_model.joblib         Original model for rollback
outputs/model_improvement_report.json Exact comparison and evaluation protocol
outputs/test_predictions.csv         Regenerated batch predictions
notebooks/                          Original EDA and modeling experiments
tests/                              Rule-search, grouping, inference and app checks
```
