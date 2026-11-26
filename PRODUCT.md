# Product

<!-- impeccable:product-schema 1 -->

## Platform

web

## Users
Primary: the student team (Jaskaran Bedi, Abhijay Nagal) presenting the project live to faculty examiners in a
review / viva at Thapar Institute, on a laptop, often mirrored to a projector. Examiners watch, ask "what if" questions,
and judge whether the team understands the ML pipeline.

## Product Purpose
An academic ML project that predicts road-accident severity (Slight / Serious / Fatal injury) from time, environment,
road, accident and driver conditions. The app is the "Practical Interface" deliverable promised in the project PPT:
enter accident conditions, get a live severity prediction. Success = a smooth, self-explanatory live demo that also
shows model performance and data insights credibly.

## Positioning
Honest evaluation over inflated numbers: the project shows why accuracy is misleading on this imbalanced data
(86% Slight), removes post-accident leakage columns, splits by accident, and offers two operating modes
(Balanced = best macro F1, Safety-first = catch more severe accidents at the cost of false alarms).

## Operating Context
- Run locally only: `.venv\Scripts\streamlit run app.py`. No hosting.
- Built with Streamlit + scikit-learn; model bundle at `models/best_model.joblib`; shared preprocessing in `src/`.
- Supporting material: notebooks `notebooks/01_eda.ipynb`, `notebooks/02_modeling.ipynb`; project PPT (PDF in repo root).

## Capabilities and Constraints
- Pages: prediction form, model performance, data insights (confirmed). No preset scenarios requested.
- Inputs limited to the model's selected features (day, time, light, weather, road surface, junction, collision type,
  number of vehicles, vehicle type, driver age band, driving experience).
- Dataset: Kaggle RTA dataset, 12,316 records (8,210 labelled train rows used for training/validation).
- Fatal class is rare (82 training rows); predictions are a risk indicator, not a certainty — the UI must not overclaim.

## Evidence on Hand
- Real validation metrics and EDA findings in the notebooks and README.md. No users, deployments or external
  validation exist; never fabricate them.

## Product Principles
1. Explain, don't just predict: every result should be understandable by an examiner in seconds.
2. Honest numbers: show trade-offs and limitations plainly.
3. Demo-proof: fast, no errors, readable on a projector.
