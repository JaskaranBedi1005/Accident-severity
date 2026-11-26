"""Generates 01_eda.ipynb and 02_modeling.ipynb (run once; then just use the notebooks)."""
from pathlib import Path
import nbformat as nbf

HERE = Path(__file__).parent


def nb(cells):
    book = nbf.v4.new_notebook()
    book.cells = [nbf.v4.new_markdown_cell(c[3:]) if c.startswith("md:") else nbf.v4.new_code_cell(c.strip())
                  for c in cells]
    book.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    return book


SETUP = """
import sys, warnings
sys.path.append('..')
warnings.filterwarnings('ignore')
import pandas as pd, numpy as np
import matplotlib.pyplot as plt, seaborn as sns
from src.features import *
sns.set_theme(style='whitegrid', palette='deep')
pd.set_option('display.max_columns', 50)
"""

# --------------------------------------------------------------------------- EDA
eda = [
"""md:# 01 · Exploratory Data Analysis — Accident Severity
**Goal:** understand the data before modelling: its size, quality, the target distribution,
and which factors appear related to severity.

Data: Kaggle RTA dataset, split into `train.csv` (8,210 rows, has labels) and `test.csv` (4,106 rows, **no labels**).""",
SETUP,
"""
train = pd.read_csv('../data/train.csv')
test = pd.read_csv('../data/test.csv')
print('train:', train.shape, ' test:', test.shape)
train.head()
""",
"""md:## 1. Data quality — missing values
Several columns have many blanks. We will **not drop rows** (we'd lose too much data); instead,
missing values become an explicit `"Unknown"` category, which the model can learn from.""",
"""
miss = (train.isna().mean()*100).sort_values(ascending=False)
miss = miss[miss > 0]
ax = miss.plot.barh(figsize=(8,5), color='#4C72B0'); ax.invert_yaxis()
ax.set_xlabel('% missing'); ax.set_title('Missing values per column (train)')
plt.tight_layout(); plt.show()
miss.round(1)
""",
"""md:## 2. Data quality — dirty / inconsistent values
The raw file contains typos and corrupted text, e.g. `statioNot a Pedestrianry` (a broken find-and-replace in the
original data), `Lorry (41?100Q)`, leading spaces (`' Church areas'`), `other` vs `Other`, `NormalNormal`,
and the placeholder `na`. These are fixed in `src/features.py → clean()`.""",
"""
for col in ['Pedestrian_movement', 'Area_accident_occured', 'Defect_of_vehicle']:
    print(col, '→', train[col].dropna().unique()[:8], '\\n')
""",
"""md:## 3. Target variable — the most important finding""",
"""
counts = train[TARGET].value_counts().reindex(CLASS_ORDER)
pct = (counts / counts.sum() * 100).round(2)
display(pd.DataFrame({'count': counts, '%': pct}))
ax = counts.plot.bar(color=['#55A868', '#DD8452', '#C44E52'], figsize=(6,4), rot=0)
for i, (c, p) in enumerate(zip(counts, pct)): ax.text(i, c+80, f'{c}\\n({p}%)', ha='center')
ax.set_title('Accident severity distribution (train)'); ax.set_ylim(0, counts.max()*1.2)
plt.tight_layout(); plt.show()
""",
"""md:**The classes are heavily imbalanced.** Only ~1% of records are fatal.
A useless model that *always* says "Slight Injury" would already score ~86% accuracy.
→ Accuracy alone is misleading here. We will judge models with **macro F1-score** and **recall on the
Serious/Fatal classes**, and use **class weighting** during training.""",
"""md:## 4. Which conditions are linked to severe accidents?
For each category we plot the **% of accidents that were Serious or Fatal** (rather than raw counts,
which mostly reflect how common a category is). The dashed line is the overall average.
Only categories with ≥ 30 accidents are shown so tiny groups don't mislead.""",
"""
df = engineer(clean(train))
df['Severe'] = (df[TARGET] != 'Slight Injury').astype(int)
base = df['Severe'].mean()*100

def severe_rate(col, ax, min_n=30):
    g = df.groupby(col)['Severe'].agg(['mean','size'])
    g = g[g['size'] >= min_n].sort_values('mean')
    (g['mean']*100).plot.barh(ax=ax, color='#C44E52')
    ax.axvline(base, ls='--', c='k', lw=1); ax.set_xlabel('% Serious + Fatal'); ax.set_ylabel(''); ax.set_title(col)

cols = ['Light_conditions', 'Weather_conditions', 'Road_surface_conditions', 'Types_of_Junction',
        'Day_of_week', 'Time_of_day', 'Age_band_of_driver', 'Driving_experience',
        'Type_of_collision', 'Number_of_vehicles_involved']
fig, axes = plt.subplots(5, 2, figsize=(14, 22))
for col, ax in zip(cols, axes.ravel()): severe_rate(col, ax)
plt.tight_layout(); plt.show()
""",
"""md:### Severity by hour of day""",
"""
h = df.groupby('Hour').agg(accidents=('Severe','size'), severe_pct=('Severe','mean'))
fig, ax1 = plt.subplots(figsize=(11,4))
ax1.bar(h.index, h['accidents'], color='#4C72B0', alpha=.6); ax1.set_ylabel('No. of accidents'); ax1.set_xlabel('Hour')
ax2 = ax1.twinx(); ax2.plot(h.index, h['severe_pct']*100, c='#C44E52', marker='o'); ax2.set_ylabel('% Serious+Fatal', color='#C44E52')
ax2.grid(False); plt.title('Accident volume and severity by hour'); plt.tight_layout(); plt.show()
""",
"""md:## 5. Strength of association with severity (Cramér's V)
Most features are categorical, so normal correlation doesn't apply. **Cramér's V** (0 = no association,
1 = perfect) measures how strongly each categorical feature is associated with the severity class.""",
"""
from scipy.stats import chi2_contingency

def cramers_v(x, y):
    t = pd.crosstab(x, y); chi2 = chi2_contingency(t)[0]; n = t.values.sum()
    r, k = t.shape
    return np.sqrt((chi2/n) / max(1, min(r-1, k-1)))

feats = prepare_features(train).columns
cv = pd.Series({c: cramers_v(df[c].astype(str), df[TARGET]) for c in feats}).sort_values()
ax = cv.plot.barh(figsize=(8,9), color='#8172B3'); ax.set_title("Cramér's V with Accident_severity")
plt.tight_layout(); plt.show()
cv.sort_values(ascending=False).head(10).round(3)
""",
"""md:## 6. Data leakage check
Columns such as `Casualty_severity`, `Number_of_casualties`, `Casualty_class`, `Age_band_of_casualty` describe
the **casualties — information that only exists after the accident**. Using them to "predict" severity is cheating
(data leakage) and would not be available in a real prediction scenario. They are removed in `prepare_features()`.

## 7. Duplicate accidents
The data has **one row per vehicle/person**, so some accidents appear 2–4 times with identical conditions and
the same label. If one copy lands in training and another in validation, scores are inflated.
We therefore build an `accident_id` and split **by accident**.""",
"""
ids = add_accident_id(train)
sizes = ids.value_counts()
print('rows:', len(train), '| unique accidents:', ids.nunique())
print('rows that belong to multi-row accidents:', sizes[sizes > 1].sum())
""",
"""md:## Summary of EDA findings
1. **Severe class imbalance:** Slight 86.3% · Serious 12.7% · Fatal 1.0% (only 82 fatal rows). Accuracy is not a
   meaningful metric here → we use macro F1 and per-class recall, plus class weighting.
2. **Data quality:** up to 36% missing in some columns (`Defect_of_vehicle`, `Service_year_of_vehicle`), plus
   corrupted text and placeholders → cleaned and filled with `"Unknown"`.
3. **Conditions linked to more severe accidents** (overall average ≈ 13.7% Serious+Fatal):
   - **Darkness with no street lighting** ≈ 27% — roughly double the average.
   - **Single-vehicle accidents** ≈ 23% (vs ≈ 12% for two-vehicle crashes).
   - **Night-time** (21:00–05:00) ≈ 17%, and **weekends** (Sat ≈ 16%).
   - **Drivers under 18** ≈ 19% and **over 51** ≈ 16%; drivers with **< 1 year experience** above average.
   - Collisions with **pedestrians** and **animals** above average; collisions with **parked vehicles** ≈ 7%.
   - Surprisingly, rain / wet roads are *not* more severe — possibly because people drive slower.
4. **Weak individual signals:** every feature has Cramér's V < 0.1 with severity. No single factor decides severity;
   it's the *combination* of factors — which is exactly why an ML model is needed, and also why we should expect
   modest (not 95%+) scores on the rare classes.
5. **Leakage & duplicates:** casualty columns are removed (post-accident info) and ~16% of rows belong to multi-row
   accidents → we split by accident.""",
]

# ---------------------------------------------------------------------- Modelling
model = [
"""md:# 02 · Modelling — Logistic Regression vs Decision Tree vs Random Forest
Pipeline (from our PPT): **clean → preprocess → train/validation split → 3 models → evaluate → tune → predict.**""",
SETUP + """
from sklearn.model_selection import StratifiedGroupKFold, GridSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             classification_report, ConfusionMatrixDisplay)
from sklearn.inspection import permutation_importance
import joblib
RS = 42
""",
"""md:## 1. Load, clean and build features
`prepare_features()` (in `src/features.py`) fixes dirty text, fills missing values with `"Unknown"`,
extracts `Hour`, `Time_of_day`, `Is_weekend` from the time, and drops ID + leakage columns.""",
"""
train = pd.read_csv('../data/train.csv')
test = pd.read_csv('../data/test.csv')

X = prepare_features(train)
y = train[TARGET]
groups = add_accident_id(train)
X_test = prepare_features(test)

CAT = [c for c in X.columns if c not in NUMERIC_FEATURES]
print(f'{X.shape[1]} features ({len(CAT)} categorical, {len(NUMERIC_FEATURES)} numeric)')
X.head(3)
""",
"""md:## 2. Train / validation split
`test.csv` has **no labels**, so we can't score on it. We hold out 20% of `train.csv` as a **validation set**.
- **Stratified** → each split keeps the same Slight/Serious/Fatal ratio (important with only 82 fatal rows).
- **Grouped by accident** → all rows of one accident stay on the same side (no leakage).""",
"""
sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RS)
tr_idx, va_idx = next(sgkf.split(X, y, groups))
X_tr, X_va, y_tr, y_va = X.iloc[tr_idx], X.iloc[va_idx], y.iloc[tr_idx], y.iloc[va_idx]
g_tr = groups.iloc[tr_idx]
print('train:', X_tr.shape, '| validation:', X_va.shape)
pd.DataFrame({'train %': y_tr.value_counts(normalize=True)*100,
              'valid %': y_va.value_counts(normalize=True)*100}).reindex(CLASS_ORDER).round(2)
""",
"""md:## 3. Preprocessing
- **Categorical** → One-Hot encoding (each category becomes a 0/1 column). `handle_unknown='ignore'` keeps the
  model from crashing if the test data has a category never seen in training.
- **Numeric** → standard scaling (needed by Logistic Regression; harmless for trees).

Everything is wrapped in a scikit-learn **Pipeline**, so preprocessing is learned only from training data.""",
"""
def make_pipe(clf):
    pre = ColumnTransformer([
        ('cat', OneHotEncoder(handle_unknown='ignore', min_frequency=5), CAT),
        ('num', StandardScaler(), NUMERIC_FEATURES)])
    return Pipeline([('prep', pre), ('clf', clf)])

def evaluate(name, pipe):
    p = pipe.predict(X_va)
    rec = recall_score(y_va, p, labels=CLASS_ORDER, average=None, zero_division=0)
    return {'model': name,
            'accuracy': accuracy_score(y_va, p),
            'precision (macro)': precision_score(y_va, p, average='macro', zero_division=0),
            'recall (macro)': recall_score(y_va, p, average='macro', zero_division=0),
            'F1 (macro)': f1_score(y_va, p, average='macro', zero_division=0),
            'recall Serious': rec[1], 'recall Fatal': rec[2]}
""",
"""md:## 4. Experiment 1 — the accuracy trap
First we train the three models **normally** and compare them with a "dumb" model that always predicts the
most common class.""",
"""
plain = {
    'Always "Slight" (dummy)': DummyClassifier(strategy='most_frequent'),
    'Logistic Regression': LogisticRegression(max_iter=2000, random_state=RS),
    'Decision Tree': DecisionTreeClassifier(random_state=RS),
    'Random Forest': RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=RS),
}
res_plain = pd.DataFrame([evaluate(n, make_pipe(m).fit(X_tr, y_tr)) for n, m in plain.items()]).set_index('model')
res_plain.round(3)
""",
r"""md:**Result — the accuracy trap in action:** Logistic Regression and Random Forest score **86% accuracy — exactly the
same as the dummy model** — because they predict "Slight Injury" for every accident (0% recall on Serious and Fatal).
The Decision Tree is the only one that tries, but it still misses all fatal accidents.
→ Without handling the imbalance, the models are useless, even though the accuracy looks great.""",
"""md:## 5. Experiment 2 — handling class imbalance with class weights
`class_weight='balanced'` tells each model that a mistake on a rare class (Fatal) costs much more than a mistake
on a common class (Slight) — weights are inversely proportional to class frequency.
This is the approach we use for our final comparison.""",
"""
balanced = {
    'Logistic Regression': LogisticRegression(max_iter=2000, class_weight='balanced', random_state=RS),
    'Decision Tree': DecisionTreeClassifier(class_weight='balanced', max_depth=12, min_samples_leaf=5, random_state=RS),
    'Random Forest': RandomForestClassifier(n_estimators=300, class_weight='balanced_subsample',
                                            min_samples_leaf=3, n_jobs=-1, random_state=RS),
}
fitted = {n: make_pipe(m).fit(X_tr, y_tr) for n, m in balanced.items()}
res_bal = pd.DataFrame([evaluate(n, p) for n, p in fitted.items()]).set_index('model')
res_bal.round(3)
""",
"""
cmp = pd.concat({'plain': res_plain.drop('Always "Slight" (dummy)'), 'balanced': res_bal})
cmp = cmp[['accuracy', 'F1 (macro)', 'recall Serious', 'recall Fatal']].unstack(0)
fig, axes = plt.subplots(1, 4, figsize=(18, 4), sharey=True)
for ax, m in zip(axes, ['accuracy', 'F1 (macro)', 'recall Serious', 'recall Fatal']):
    cmp[m][['plain', 'balanced']].plot.barh(ax=ax, color=['#BBBBBB', '#4C72B0'], legend=(m == 'accuracy'))
    ax.set_title(m); ax.set_xlim(0, 1); ax.set_ylabel('')
plt.suptitle('Plain vs class-weighted models (validation set)', y=1.03); plt.tight_layout(); plt.show()
""",
"""md:### Confusion matrices (class-weighted models)
Rows = true class, columns = predicted class. The diagonal is correct predictions. We especially want the
bottom-right (Fatal predicted as Fatal) to be as high as possible.""",
"""
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
for ax, (n, p) in zip(axes, fitted.items()):
    ConfusionMatrixDisplay.from_estimator(p, X_va, y_va, labels=CLASS_ORDER, ax=ax, colorbar=False, cmap='Blues')
    ax.set_title(n); ax.tick_params(axis='x', rotation=20)
plt.tight_layout(); plt.show()
""",
r"""md:**Result:** class weights make the models actually predict the rare classes, but each model reacts differently:
- **Logistic Regression** catches **40% of Serious** and **29% of Fatal** accidents (5 of 17), but accuracy falls to 54% —
  it raises a lot of false alarms on slight accidents.
- **Decision Tree** over-corrects even more (55% Serious recall, 44% accuracy) and is the weakest overall (macro F1 0.28).
- **Random Forest** stays conservative: high accuracy (86%) and the best precision, but still rarely predicts Serious/Fatal.

This is the classic **precision–recall trade-off**: catching more severe accidents costs more false alarms.
Random Forest has the best overall balance (macro F1), so we continue with it.""",
"""md:## 6. Feature selection — do we need all 26 features?
EDA showed many features are only weakly related to severity, and several (driver education, vehicle
owner/service-year/defect, lanes, road alignment, area, vehicle movement…) add almost nothing. Irrelevant features
add **noise**: with so few Serious/Fatal examples, the trees start splitting on random patterns. We compare the
class-weighted Random Forest on all features vs a **13-feature core set** (time, environment, junction, accident
type, vehicle type, driver age & experience), using 5-fold grouped CV and the validation set.""",
"""
from sklearn.model_selection import cross_val_score
print('Selected features:', SELECTED_FEATURES)
rf_cfg = dict(n_estimators=300, class_weight='balanced_subsample', max_depth=15, min_samples_leaf=5, n_jobs=-1, random_state=RS)
cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RS)

rows = []
for name, cols in [('All 26 features', list(X.columns)), ('13 selected features', SELECTED_FEATURES)]:
    CAT = [c for c in cols if c not in NUMERIC_FEATURES]
    p = make_pipe(RandomForestClassifier(**rf_cfg))
    cv_f1 = cross_val_score(p, X_tr[cols], y_tr, groups=g_tr, cv=cv, scoring='f1_macro').mean()
    pred = p.fit(X_tr[cols], y_tr).predict(X_va[cols])
    rec = recall_score(y_va, pred, labels=CLASS_ORDER, average=None, zero_division=0)
    rows.append({'features': name, 'CV macro F1': cv_f1, 'valid macro F1': f1_score(y_va, pred, average='macro'),
                 'valid accuracy': accuracy_score(y_va, pred), 'recall Serious': rec[1], 'recall Fatal': rec[2]})
pd.DataFrame(rows).set_index('features').round(3)
""",
"""
# From here on we use only the selected features
X, X_tr, X_va, X_test = X[SELECTED_FEATURES], X_tr[SELECTED_FEATURES], X_va[SELECTED_FEATURES], X_test[SELECTED_FEATURES]
CAT = [c for c in SELECTED_FEATURES if c not in NUMERIC_FEATURES]
print('X_tr:', X_tr.shape, '| categorical:', len(CAT))
""",
"""md:## 6b. Feature engineering
Trees see categories like `"Under 18"` or `"Darkness - no lighting"` only as unrelated one-hot columns. We add six
numeric features that encode patterns found in the EDA directly (`add_engineered()` in `src/features.py`):

| Feature | Meaning | Why |
|---|---|---|
| `Driver_age_num`, `Experience_num` | age band / experience as ordered numbers | lets a tree split "younger than…" / "less experienced than…" in one step |
| `Is_dark` | any darkness condition | darkness without lighting ≈ 2× more severe |
| `Single_vehicle` | exactly 1 vehicle | single-vehicle crashes ≈ 2× more severe |
| `Hour_sin`, `Hour_cos` | hour as a point on a 24-hour circle | 23:00 and 01:00 become close, unlike the raw number 23 vs 1 |""",
"""
from src.features import add_engineered, ENGINEERED_FEATURES, MODEL_FEATURES
BASE_NUMERIC = list(NUMERIC_FEATURES)
X_tr_fe = add_engineered(X_tr)
rows = []
for name, Xa, num in [('13 selected features', X_tr, BASE_NUMERIC),
                      ('13 selected + 6 engineered', X_tr_fe, BASE_NUMERIC + ENGINEERED_FEATURES)]:
    NUMERIC_FEATURES = num                                   # make_pipe scales these as numbers
    CAT = [c for c in Xa.columns if c not in NUMERIC_FEATURES]
    s = cross_val_score(make_pipe(RandomForestClassifier(**rf_cfg)), Xa, y_tr, groups=g_tr, cv=cv, scoring='f1_macro')
    rows.append({'features': name, 'CV macro F1 (mean)': s.mean(), 'CV macro F1 (std)': s.std()})
display(pd.DataFrame(rows).set_index('features').round(3))

X, X_tr, X_va, X_test = add_engineered(X), X_tr_fe, add_engineered(X_va), add_engineered(X_test)
CAT = [c for c in MODEL_FEATURES if c not in NUMERIC_FEATURES]
print('final model input:', X_tr.shape[1], 'columns')
""",
r"""md:**Result:** the six engineered features raise CV macro F1 from **0.445 to 0.476**. The fold-to-fold standard
deviation is about 0.02, so the gain is larger than the noise. The final model uses these 19 columns; the web app still
asks for only 11 inputs, because the engineered columns are computed from them.""",
r"""md:**Result: fewer features → a better model.** With the 13 selected features, CV macro F1 rises from **0.353 to 0.445**,
and on the validation set Fatal recall goes from **0% to 18%** and Serious recall from 4% to 22%.
The dropped columns were mostly noise (or mostly "Unknown" — e.g. `Service_year_of_vehicle` and `Defect_of_vehicle` are
over 30% missing) and were distracting the trees. A smaller input set also makes the web app simpler to use.""",
"""md:## 7. Hyperparameter tuning (Random Forest)
`GridSearchCV` tries every combination below using **5-fold grouped, stratified cross-validation on the training
part only** (validation set stays untouched) and picks the one with the best macro F1.""",
"""
grid = {
    'clf__n_estimators': [300],
    'clf__max_depth': [None, 25, 15, 10],
    'clf__min_samples_leaf': [1, 3, 5, 10],
    'clf__max_features': ['sqrt', 0.3],
}
rf = make_pipe(RandomForestClassifier(class_weight='balanced_subsample', n_jobs=-1, random_state=RS))
search = GridSearchCV(rf, grid, scoring='f1_macro', cv=cv, n_jobs=1)
search.fit(X_tr, y_tr, groups=g_tr)
print('best params:', search.best_params_)
print('best CV macro-F1: %.3f' % search.best_score_)

best = search.best_estimator_
final_tbl = pd.concat([res_bal, pd.DataFrame([evaluate('Random Forest (13 features, tuned)', best)]).set_index('model')])
display(final_tbl.round(3))
""",
r"""md:**Result:** best settings are 300 trees, `max_depth=25`, `min_samples_leaf=5`, `max_features=0.3`
(CV macro F1 = 0.481). On the validation set the tuned forest reaches **macro F1 = 0.440** (vs 0.321 for the
original Random Forest), but it still predicts "Slight" most of the time (Fatal recall 12%). The next step fixes this.""",
"""md:## 8. Decision-threshold tuning — two operating modes
A classifier normally predicts the class with the **highest probability**. With 86% of accidents being "Slight",
the Slight probability usually wins — even when the model *has* noticed a raised risk (e.g. P(Fatal) = 15% instead of
the usual 1%). Fix: multiply each class probability by a weight before choosing the class.

The weights are learned on **out-of-fold cross-validation predictions of the training part** (never on the
validation set). We learn two sets, for two different goals:

| Mode | Weights chosen to maximise | Meaning |
|---|---|---|
| **Balanced** | macro F1 | best trade-off between catching severe accidents and avoiding false alarms |
| **Safety-first** | balanced accuracy (average recall of the 3 classes) | every class counts equally — missing a Fatal accident is treated as seriously as missing many Slight ones; more false alarms are accepted |""",
"""
from sklearn.model_selection import cross_val_predict
from sklearn.metrics import balanced_accuracy_score
from src.model_utils import WeightedProbClassifier, search_class_weights

oof = cross_val_predict(best, X_tr, y_tr, groups=g_tr, cv=cv, method='predict_proba')
modes = {}
for mode, obj in [('Balanced', 'f1_macro'), ('Safety-first', 'balanced_accuracy')]:
    w, s = search_class_weights(oof, y_tr.values, best.classes_, objective=obj)
    modes[mode] = w
    print(f'{mode:13s} weights: Serious x{w["Serious Injury"]}, Fatal x{w["Fatal injury"]}   (CV {obj} = {s:.3f})')

mode_models = {m: WeightedProbClassifier(best, w) for m, w in modes.items()}
rows = []
for m, est in mode_models.items():
    pv = est.predict(X_va)
    r = evaluate(f'RF tuned — {m} mode', est)
    r['balanced accuracy'] = balanced_accuracy_score(y_va, pv)
    r['Fatal predicted'] = int((pv == 'Fatal injury').sum())
    rows.append(r)
final_tbl = pd.concat([final_tbl, pd.DataFrame(rows).set_index('model')])
display(final_tbl.round(3))
print('validation set has', (y_va == 'Fatal injury').sum(), 'fatal and', (y_va == 'Serious Injury').sum(), 'serious accidents')
""",
"""
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
for ax, (m, est) in zip(axes, mode_models.items()):
    ConfusionMatrixDisplay.from_estimator(est, X_va, y_va, labels=CLASS_ORDER, ax=ax, colorbar=False, cmap='Blues')
    ax.set_title(f'{m} mode — validation'); ax.tick_params(axis='x', rotation=20)
plt.tight_layout(); plt.show()
for m, est in mode_models.items():
    print(f'===== {m} mode'); print(classification_report(y_va, est.predict(X_va), labels=CLASS_ORDER, digits=3))
""",
r"""md:**Result (strictly held-out validation set):**

| Mode | Weights (Serious, Fatal) | Accuracy | Macro F1 | Serious recall | Fatal recall | Fatal predicted (of 1,643) |
|---|---|---|---|---|---|---|
| Balanced | ×1.5, ×1.0 | 78.3% | 0.447 | 39% | 12% (2 of 17) | 11 |
| Safety-first | ×2.5, ×6.0 | 53.2% | 0.350 | **71%** | **35% (6 of 17)** | 136 |

- **Balanced** gives the best trade-off between catching severe accidents and false alarms.
- **Safety-first** catches **71% of Serious** and **35% of Fatal** accidents, at the cost of many false alarms (only ~4%
  of its Fatal predictions are truly fatal). It is the right choice when *missing* a severe accident is far worse than
  a false alarm, e.g. deciding how fast to dispatch an ambulance.

**Caveat:** these weights were learned from the training part only (65 fatal cases), and the validation set has only
17 fatal cases, so a single case moves Fatal recall by 6 points. Section 9b gives the more reliable estimate.""",
"""md:## 9. Which factors matter most? (Feature importance)
We use **permutation importance**: shuffle one original column at a time on the validation set and measure how
much macro F1 drops. A bigger drop = the model relies on that feature more. Unlike the built-in RF importance,
this works on the original columns (not dozens of one-hot columns) and isn't biased towards many-category features.""",
"""
pi = permutation_importance(mode_models['Balanced'], X_va, y_va, scoring='f1_macro', n_repeats=10, random_state=RS, n_jobs=1)
imp = pd.DataFrame({'mean': pi.importances_mean, 'std': pi.importances_std}, index=X_va.columns).sort_values('mean')
ax = imp['mean'].plot.barh(xerr=imp['std'], figsize=(8,6), color='#55A868')
ax.set_xlabel('Drop in macro F1 when shuffled'); ax.set_title('Predictors of accident severity (permutation importance)')
plt.tight_layout(); plt.show()
imp.sort_values('mean', ascending=False).round(4)
""",
r"""md:**Result:** the strongest predictors are **junction type, day of week, hour of day (both raw and as a 24-hour
cycle), number of vehicles, road surface and weekend**, followed by weather, collision type and light. This agrees
with the EDA (night-time, weekends and single-vehicle crashes were the most severe). Some engineered flags (`Is_dark`,
`Experience_num`) show about zero importance. The same information is also in the original columns, so shuffling just
one copy costs the model little.""",
"""md:## 9b. A more reliable estimate: nested 5-fold cross-validation on all labelled data
The validation set has only **17 fatal accidents**, so a single case moves Fatal recall by 6 points, and the mode
weights learned from the training part (65 fatal cases) are themselves noisy. For the headline numbers we use
**all 8,210 labelled rows (82 fatal)**:

1. Out-of-fold probabilities for every row from 5-fold grouped, stratified CV.
2. For each fold, the mode weights are learned **only from the other four folds** and then applied to that fold
   (nested — the fold being scored never influences its own thresholds).
3. Report mean ± standard deviation across the five folds.

Finally, the weights for the deployed model are learned from all out-of-fold predictions (more fatal examples →
more stable weights).""",
"""
pipe_cv = make_pipe(RandomForestClassifier(class_weight='balanced_subsample', n_jobs=-1, random_state=RS)).set_params(**search.best_params_)
oof_all = cross_val_predict(pipe_cv, X, y, groups=groups, cv=cv, method='predict_proba')
classes = np.array(sorted(y.unique()))
objectives = {'Balanced': 'f1_macro', 'Safety-first': 'balanced_accuracy'}
cv_rows = {m: [] for m in objectives}
for a, b in cv.split(X, y, groups):
    for m, obj in objectives.items():
        w, _ = search_class_weights(oof_all[a], y.values[a], classes, objective=obj)
        pred = classes[np.argmax(oof_all[b] * np.array([w[c] for c in classes]), axis=1)]; yt = y.values[b]
        rec = recall_score(yt, pred, labels=CLASS_ORDER, average=None, zero_division=0)
        cv_rows[m].append({'accuracy': accuracy_score(yt, pred), 'macro F1': f1_score(yt, pred, average='macro'),
                           'balanced accuracy': balanced_accuracy_score(yt, pred),
                           'recall Slight': rec[0], 'recall Serious': rec[1], 'recall Fatal': rec[2]})
cv_summary = pd.concat({m: pd.DataFrame(r).agg(['mean', 'std']).T for m, r in cv_rows.items()}, axis=1)
display(cv_summary.round(3))

modes = {m: search_class_weights(oof_all, y.values, classes, objective=obj)[0] for m, obj in objectives.items()}
for m, w in modes.items():
    print(f'deployed {m:13s} weights: Serious x{w["Serious Injury"]}, Fatal x{w["Fatal injury"]}')
""",
r"""md:**Result: these are the headline numbers of the project** (mean ± std over 5 folds, all 8,210 rows):

| Mode | Accuracy | Macro F1 | Balanced accuracy | Serious recall | Fatal recall |
|---|---|---|---|---|---|
| **Balanced** | **79.7% ± 2.4** | **0.476 ± 0.037** | 0.469 | 30% | 23% ± 12 |
| **Safety-first** | 61.2% ± 1.3 | 0.387 ± 0.007 | **0.593 ± 0.045** | 51% | **64% ± 17** |

Deployed weights (learned from all out-of-fold predictions): Balanced: Serious ×1.25, Fatal ×1.0; Safety-first:
Serious ×2.0, Fatal ×6.0. Fatal recall varies a lot between folds (±12–17 points) because each fold holds only about
16 fatal accidents. That is an honest limit of this dataset.""",
"""md:## 10. Final model → predict `test.csv`
Retrain the tuned Random Forest on **all** labelled data (train + validation), keep both sets of learned weights,
save everything for the web app (default mode: **Safety-first**), and predict the unlabelled test set.""",
"""
rf_final = make_pipe(RandomForestClassifier(class_weight='balanced_subsample', n_jobs=-1, random_state=RS))
rf_final.set_params(**search.best_params_)
final = WeightedProbClassifier(rf_final, modes['Safety-first']).fit(X, y)
from sklearn.metrics import confusion_matrix
report = {   # evaluation results shown on the app's "Model performance" page
    'validation': final_tbl, 'cv': cv_summary, 'importance': imp['mean'].sort_values(ascending=False),
    'confusion': {m: confusion_matrix(y_va, est.predict(X_va), labels=CLASS_ORDER) for m, est in mode_models.items()},
    'best_params': search.best_params_, 'n_train': len(y), 'n_val': len(y_va),
    'val_counts': y_va.value_counts().reindex(CLASS_ORDER).to_dict(),
}
joblib.dump({'model': final, 'modes': modes, 'default_mode': 'Safety-first',
             'features': list(X.columns), 'categorical': CAT, 'report': report,
             'options': {c: sorted(X[c].unique().tolist()) for c in CAT}}, '../models/best_model.joblib')

proba = final.predict_proba(X_test)
out = pd.DataFrame({'Num': test['Num']})
for m, w in modes.items():
    out[f'Predicted ({m})'] = WeightedProbClassifier(final.estimator, w).predict(X_test)
for i, c in enumerate(final.classes_): out[f'P({c})'] = proba[:, i].round(3)
out.to_csv('../outputs/test_predictions.csv', index=False)
print('saved models/best_model.joblib and outputs/test_predictions.csv')
display(pd.DataFrame({m: out[f'Predicted ({m})'].value_counts(normalize=True).reindex(CLASS_ORDER).mul(100).round(1)
                      for m in modes}).rename_axis('% of test predictions'))
out.head()
""",
r"""md:**Test-set predictions:** in Balanced mode the predicted mix (86.2% Slight, 13.4% Serious, 0.4% Fatal) is close
to the real training mix (86.3 / 12.7 / 1.0), though it under-predicts Fatal. Safety-first mode deliberately flags many
more accidents as Serious (33%) or Fatal (10%).

## Conclusion
- Full pipeline: cleaning → EDA → leakage removal → grouped stratified split → 3 models → class weights →
  feature selection → feature engineering → tuning → threshold tuning → nested cross-validation.
- **Accuracy is misleading** here: a model that always predicts "Slight" gets 86%.
- The biggest gains came from **feature selection** (26 → 13 features, macro F1 +0.09) and **feature engineering**
  (+0.03). Gradient boosting, Extra Trees and model ensembles were also tried (see README) and did not beat the Random Forest.
- Final model: **tuned Random Forest** with two operating modes. **Balanced**: 79.7% accuracy, macro F1 0.476.
  **Safety-first**: catches 64% of fatal accidents at 61% accuracy. Both modes are available in the web app.
- Key risk factors: junction type, day of week, hour (night), number of vehicles (single-vehicle crashes), road surface.

**Future scope:** more data (especially fatal cases), features such as speed limit and exact location,
and cost-sensitive learning based on the real cost of missing a fatal accident.""",
]

if __name__ == '__main__':
    nbf.write(nb(eda), HERE / '01_eda.ipynb')
    nbf.write(nb(model), HERE / '02_modeling.ipynb')
    print('notebooks written')
