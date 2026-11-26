# Accident Severity Prediction Using Machine Learning

Predicts road-accident severity (**Slight / Serious / Fatal injury**) from environmental, road, driver,
vehicle and accident features. Thapar Institute — Jaskaran Bedi (1024170097), Abhijay Nagal (1024170013).

## Project structure
```
data/            train.csv (8,210 labelled rows), test.csv (4,106 unlabelled rows)
notebooks/
  01_eda.ipynb        data quality, class imbalance, risk factors, leakage & duplicate checks
  02_modeling.ipynb   LR vs DT vs RF, class weights, tuning, threshold tuning, feature importance
  build_notebooks.py  regenerates both notebooks from source
src/
  features.py     cleaning + feature engineering (shared by notebooks and app)
  model_utils.py  probability-threshold tuning for imbalanced classes
models/best_model.joblib     final model (tuned Random Forest + thresholds)
outputs/test_predictions.csv predictions for test.csv
app.py           Streamlit input form for live predictions
```

## How to run
```powershell
python -m venv .venv
.venv\Scripts\pip install -r requirements-dev.txt   # app + notebooks (requirements.txt = app only)
.venv\Scripts\jupyter notebook            # open notebooks/ and run 01 then 02
.venv\Scripts\streamlit run app.py        # web app at http://localhost:8501
```

## Results (validation set, 1,643 rows, split by accident)
| Model | Accuracy | Macro F1 | Serious recall | Fatal recall |
|---|---|---|---|---|
| Always "Slight" (dummy) | 0.862 | 0.309 | 0.00 | 0.00 |
| Logistic Regression (balanced, 26 features) | 0.535 | 0.318 | 0.40 | 0.29 |
| Decision Tree (balanced, 26 features) | 0.439 | 0.275 | 0.55 | 0.12 |
| Random Forest (balanced, 26 features) | 0.864 | 0.321 | 0.02 | 0.00 |
| RF, 13 + 6 engineered features, tuned — Balanced mode | 0.783 | 0.447 | 0.39 | 0.12 |
| RF, 13 + 6 engineered features, tuned — Safety-first mode | 0.532 | 0.350 | 0.71 | 0.35 |

The validation set holds only 17 fatal cases, so the **headline numbers** come from nested 5-fold cross-validation
over all 8,210 labelled rows (82 fatal), mean ± std:

| Final model | Accuracy | Macro F1 | Balanced accuracy | Serious recall | Fatal recall |
|---|---|---|---|---|---|
| **Balanced mode** | **79.7% ± 2.4** | **0.476 ± 0.037** | 0.469 | 30% | 23% ± 12 |
| **Safety-first mode** (app default) | 61.2% ± 1.3 | 0.387 | **0.593 ± 0.045** | 51% | **64% ± 17** |

- **Feature selection** (26 → 13 features) gave the biggest gain, and **feature engineering** (ordered age and experience,
  darkness and single-vehicle flags, cyclic hour) added +0.03 macro F1.
- Also tried, but not better than the Random Forest: HistGradientBoosting, Extra Trees, Logistic Regression with engineered
  features, and soft-voting ensembles (CV macro F1 0.43–0.48).
- **Balanced mode** maximises macro F1; **Safety-first mode** maximises balanced accuracy, so it flags Serious/Fatal
  far more often at the cost of more false alarms.
- Key predictors: junction type, day of week, hour of day, number of vehicles, road surface.
