"""Accident Severity Predictor — Streamlit web app.

Run:  .venv\\Scripts\\streamlit run app.py
"""
import datetime as dt
import html

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st

from src.features import CLASS_ORDER, TARGET, clean, engineer, model_input

st.set_page_config(page_title="Accident Severity Predictor", page_icon="static/favicon.svg", layout="wide")

# ---------------------------------------------------------------- palette (road paint)
ASPHALT, ASPHALT_2 = "#2B2D31", "#3A3D42"
MARKING = "#F2C230"            # thermoplastic road-marking yellow
WHITE = "#F4F5F2"              # retroreflective white
CONCRETE, KERB = "#EDEFEC", "#CFD3CE"
INK, INK_2 = "#1E2023", "#55595F"
SEV = {"Slight Injury": "#2E9E5B", "Serious Injury": "#E08A1E", "Fatal injury": "#D2362B"}      # fills / lines
SEV_TEXT = {"Slight Injury": "#23804A", "Serious Injury": "#A8620C", "Fatal injury": "#C0302A"}  # text on white
SHORT = {"Slight Injury": "Slight", "Serious Injury": "Serious", "Fatal injury": "Fatal"}
LABEL = {"Slight Injury": "Slight injury", "Serious Injury": "Serious injury", "Fatal injury": "Fatal injury"}
FEATURE_LABEL = {
    "Types_of_Junction": "Junction type", "Day_of_week": "Day of week", "Hour": "Hour of day",
    "Hour_cos": "Hour on 24-h cycle (cos)", "Hour_sin": "Hour on 24-h cycle (sin)",
    "Number_of_vehicles_involved": "Vehicles involved", "Road_surface_conditions": "Road surface",
    "Is_weekend": "Weekend", "Weather_conditions": "Weather", "Type_of_collision": "Type of collision",
    "Light_conditions": "Light", "Driver_age_num": "Driver age (ordered)", "Age_band_of_driver": "Driver age band",
    "Driving_experience": "Driving experience", "Single_vehicle": "Single vehicle", "Time_of_day": "Time of day",
    "Type_of_vehicle": "Vehicle type", "Experience_num": "Experience (ordered)", "Is_dark": "Darkness",
}


def pct_100(values):
    """Round shares to whole percents that sum to exactly 100 (largest remainder)."""
    raw = np.asarray(values, dtype=float) / np.sum(values) * 100
    base = np.floor(raw).astype(int)
    for i in np.argsort(-(raw - base))[: 100 - base.sum()]:
        base[i] += 1
    return base


def html_table(df, highlight=None, index_name=""):
    """Right-aligned numeric table in the app's own type (st.dataframe cannot align or set the face)."""
    head = f"<th class='l'>{html.escape(index_name)}</th>" + "".join(f"<th>{html.escape(str(c))}</th>" for c in df.columns)
    rows = ""
    for idx, r in df.iterrows():
        cells = "".join(
            f"<td class='{'best' if highlight == (idx, c) else ''}'>{html.escape(str(v))}</td>" for c, v in r.items())
        rows += f"<tr><th class='l'>{html.escape(str(idx))}</th>{cells}</tr>"
    return f"<div class='tbl-wrap'><table class='num'><thead><tr>{head}</tr></thead><tbody>{rows}</tbody></table></div>"

CSS = f"""
<style>
html, body, [class*="st-"] {{ font-variant-numeric: tabular-nums; }}
::selection {{ background: {MARKING}; color: {ASPHALT}; }}
* {{ scrollbar-color: {KERB} transparent; }}
header[data-testid="stHeader"] {{ background: transparent; }}
.block-container {{ padding-top: 0 !important; max-width: 1320px; }}
:focus-visible {{ outline: 2px solid {MARKING} !important; outline-offset: 2px; }}

/* asphalt header band with a lane-dash rule (full bleed) */
.road-head {{ background: {ASPHALT}; color: {WHITE}; width: 100vw; margin-left: calc(50% - 50vw);
  padding: 30px max(1rem, calc(50vw - 580px)) 0; box-sizing: border-box; }}
.road-head h1 {{ font-size: 2rem; font-weight: 800; letter-spacing: -0.01em; margin: 0; padding: 0; color: {WHITE}; line-height: 1.15; }}
.road-head p {{ color: #B9BCB8; margin: 6px 0 0; font-size: 0.95rem; }}
.road-head .dash {{ height: 5px; margin-top: 22px;
  background: repeating-linear-gradient(90deg, {MARKING} 0 56px, transparent 56px 92px); }}
.road-head {{ padding-bottom: 18px; }}
.stTabs {{ margin-top: -1rem; }}

/* tabs sit on the asphalt like lanes */
.stTabs div:has(> [data-testid="stTab"]) {{ background: {ASPHALT}; width: 100vw; margin-left: calc(50% - 50vw);
  padding: 0 max(1rem, calc(50vw - 580px)); box-sizing: border-box; gap: 32px; border: 0 !important; overflow-x: auto; }}
.stTabs [data-testid="stTab"] {{ color: #C4C7C2 !important; padding: 4px 0 12px; border: 0 !important; background: transparent !important; }}
.stTabs [data-testid="stTab"] p {{ font-weight: 600; font-size: 1rem; color: inherit !important; }}
.stTabs [data-testid="stTab"]:hover {{ color: {WHITE} !important; }}
.stTabs [data-testid="stTab"][aria-selected="true"] {{ color: {MARKING} !important; box-shadow: inset 0 -4px 0 {MARKING}; }}
.stTabs [data-testid="stTabPanel"] {{ padding-top: 28px; }}

/* input groups: white panels on the concrete ground */
.group-name {{ font-size: 0.8rem; font-weight: 700; letter-spacing: 0.08em; text-transform: uppercase; color: {INK_2}; margin: 0 0 2px; }}
[class*="st-key-grp_"], [class*="st-key-pnl_"] {{ background: #FFFFFF; }}
[data-testid="stTimeInput"] * {{ font-family: "Overpass", sans-serif !important; }}

/* mode selector: selected segment painted asphalt with marking-yellow text */
[data-testid="stButtonGroup"] button[aria-checked] {{ background: #FFFFFF; border-color: {KERB} !important; color: {INK}; font-weight: 600;
  min-height: 42px; padding: 0 20px; }}
[data-testid="stButtonGroup"] button[aria-checked="true"] {{ background: {ASPHALT} !important; color: {MARKING} !important;
  border-color: {ASPHALT} !important; }}
[data-testid="stButtonGroup"] button[aria-checked="true"] p {{ color: {MARKING} !important; font-weight: 700; }}
[data-testid="stButtonGroup"] button[aria-checked]:hover p {{ text-decoration: underline; text-underline-offset: 3px; }}

/* lane-dash section divider, reused from the header rule */
.lane-rule {{ height: 4px; margin: 8px 0 4px; background: repeating-linear-gradient(90deg, {MARKING} 0 40px, transparent 40px 66px); }}
.chart-title {{ font-size: 1.05rem; font-weight: 700; margin: 0; padding: 0; line-height: 1.3; }}
.chart-sub {{ color: {INK_2}; font-size: 0.88rem; margin: 2px 0 6px; }}

/* numeric tables */
.tbl-wrap {{ overflow-x: auto; }}
table.num {{ border-collapse: collapse; width: 100%; background: #FFFFFF; font-size: 0.88rem; }}
table.num th, table.num td {{ padding: 8px 9px; border: 1px solid {KERB}; text-align: right; white-space: nowrap; }}
table.num thead th {{ white-space: normal; vertical-align: bottom; line-height: 1.25; }}
table.num thead th {{ background: {CONCRETE}; font-weight: 700; color: {INK}; }}
table.num th.l {{ text-align: left; font-weight: 500; }}
table.num td.best {{ background: #FBEFC4; font-weight: 800; }}

/* result */
.result {{ background: #FFFFFF; border: 1px solid {KERB}; border-radius: 4px; padding: 26px 28px 24px; }}
.result h2 {{ font-size: 3.4rem; font-weight: 800; line-height: 1; margin: 0; padding: 0; letter-spacing: -0.02em; }}
.result .meta {{ color: {INK_2}; margin: 10px 0 22px; font-size: 1rem; }}
.carriageway {{ display: flex; min-height: 96px; background: {ASPHALT}; border-radius: 3px; overflow: hidden; }}
.lane {{ position: relative; padding: 12px 10px 20px 12px; color: {WHITE}; min-width: 56px; box-sizing: border-box; }}
@media (max-width: 480px) {{ .lane {{ min-width: 44px; padding: 10px 6px 20px 8px; }} .lane .name {{ font-size: 0.72rem; }}
  .lane .val {{ font-size: 1.05rem; }} .lane .tag {{ font-size: 0.58rem; }} }}
.lane + .lane {{ border-left: 4px dashed {WHITE}; }}
.lane .name {{ font-weight: 600; font-size: 0.95rem; }}
.lane .val {{ font-size: 1.6rem; font-weight: 800; line-height: 1.2; }}
.lane .edge {{ position: absolute; left: 0; right: 0; bottom: 0; height: 9px; }}
.lane.pick {{ background: {ASPHALT_2}; }}
.lane .tag {{ display: block; width: fit-content; margin-top: 4px; padding: 1px 5px 0; background: {MARKING}; color: {ASPHALT};
  font-size: 0.66rem; font-weight: 800; letter-spacing: 0.04em; text-transform: uppercase; border-radius: 2px; }}
.legend {{ display: flex; justify-content: space-between; color: {INK_2}; font-size: 0.85rem; margin-top: 8px; gap: 16px; }}
.factors {{ margin-top: 22px; border-top: 1px solid {KERB}; padding-top: 16px; }}
.factors h3 {{ font-size: 1rem; font-weight: 700; margin: 0 0 10px; padding: 0; }}
.factor {{ display: grid; grid-template-columns: 1fr auto; gap: 12px; padding: 7px 0; border-bottom: 1px dashed {KERB}; }}
.factor b {{ font-weight: 700; }}
.factor small {{ color: {INK_2}; }}
.none {{ color: {INK_2}; }}
.note {{ color: {INK_2}; font-size: 0.9rem; }}
.lead {{ font-size: 1.1rem; max-width: 72ch; }}
table.cm {{ border-collapse: collapse; font-size: 0.95rem; margin-top: 6px; }}
table.cm th, table.cm td {{ padding: 8px 12px; text-align: right; border: 1px solid {KERB}; }}
table.cm th {{ background: {CONCRETE}; font-weight: 600; }}
table.cm td.hit {{ font-weight: 700; }}
</style>
"""


# ---------------------------------------------------------------- data + model
@st.cache_resource
def load_bundle():
    return joblib.load("models/best_model.joblib")


@st.cache_data
def load_training_data():
    df = engineer(clean(pd.read_csv("data/train.csv")))
    df["Severe"] = (df[TARGET] != "Slight Injury").astype(int)
    return df


bundle = load_bundle()
model, options, modes, report = bundle["model"], bundle["options"], bundle["modes"], bundle["report"]
train = load_training_data()
BASE_RATE = train["Severe"].mean() * 100


def rate(mask) -> float:
    return train.loc[mask, "Severe"].mean() * 100


# ---------------------------------------------------------------- altair theme
def road_theme():
    return {"config": {
        "font": "Overpass", "background": "#FFFFFF",
        "view": {"stroke": None},
        "axis": {"labelColor": INK_2, "titleColor": INK_2, "gridColor": "#E4E7E3", "domainColor": KERB,
                 "tickColor": KERB, "labelFontSize": 12, "titleFontSize": 12, "titleFontWeight": 600},
        "legend": {"labelColor": INK_2, "titleColor": INK_2},
        "title": {"color": INK, "fontSize": 15, "fontWeight": 700, "anchor": "start", "subtitleColor": INK_2},
    }}


if hasattr(alt, "theme"):            # Altair >= 5.5
    alt.theme.register("road", enable=True)(road_theme)
else:
    alt.themes.register("road", road_theme)
    alt.themes.enable("road")

st.html(CSS)
st.html(f"""
<div class="road-head">
  <h1>Accident Severity Predictor</h1>
  <p>Predicts whether a road accident is Slight, Serious or Fatal from 11 conditions. Random Forest, trained on 8,210 accident records.</p>
  <div class="dash"></div>
</div>""")

tab_predict, tab_perf, tab_data = st.tabs(["Predict", "Model performance", "Data insights"])


def pick(label, col, default, where):
    opts = [o for o in options[col] if o != "Unknown"] or options[col]
    return where.selectbox(label, opts, index=opts.index(default) if default in opts else 0)


# ================================================================ PREDICT
with tab_predict:
    left, right = st.columns([5, 7], gap="large")

    with left:
        mode = st.segmented_control(
            "Prediction mode", list(modes), default=bundle["default_mode"], key="mode",
            help="Safety-first treats all three classes as equally important, so it flags Serious and Fatal far "
                 "more often (more severe accidents caught, more false alarms). Balanced gives the best overall "
                 "trade-off. In the improved model, its decision rules maximise macro F1 while targeting "
                 "at least 82% accuracy on training cross-validation predictions; unseen results can differ.") or bundle["default_mode"]

        with st.container(border=True, key="grp_when"):
            st.html('<p class="group-name">When</p>')
            c1, c2 = st.columns(2)
            day = pick("Day of week", "Day_of_week", "Friday", c1)
            time = c2.time_input("Time of accident", dt.time(17, 0), step=dt.timedelta(minutes=15))

        with st.container(border=True, key="grp_conditions"):
            st.html('<p class="group-name">Conditions</p>')
            c1, c2 = st.columns(2)
            light = pick("Light", "Light_conditions", "Daylight", c1)
            weather = pick("Weather", "Weather_conditions", "Normal", c2)
            surface = pick("Road surface", "Road_surface_conditions", "Dry", c1)
            junction = pick("Junction type", "Types_of_Junction", "Y Shape", c2)

        with st.container(border=True, key="grp_accident"):
            st.html('<p class="group-name">Accident and driver</p>')
            collision = pick("Type of collision", "Type_of_collision", "Vehicle with vehicle collision", st)
            c1, c2 = st.columns(2)
            n_veh = c1.number_input("Vehicles involved", 1, 7, 2)
            vtype = pick("Vehicle type", "Type_of_vehicle", "Automobile", c2)
            age = pick("Driver age band", "Age_band_of_driver", "31-50", c1)
            exp = pick("Driving experience", "Driving_experience", "5-10yr", c2)

    raw = pd.DataFrame([{
        "Time": time.strftime("%H:%M:%S"), "Day_of_week": day, "Light_conditions": light,
        "Weather_conditions": weather, "Road_surface_conditions": surface, "Types_of_Junction": junction,
        "Type_of_collision": collision, "Number_of_vehicles_involved": int(n_veh), "Type_of_vehicle": vtype,
        "Age_band_of_driver": age, "Driving_experience": exp,
    }])
    X = model_input(raw)[bundle["features"]]
    proba = pd.Series(model.predict_proba(X)[0], index=model.classes_).reindex(CLASS_ORDER)
    w = modes[mode]
    pred = max(CLASS_ORDER, key=lambda c: proba[c] * w[c])

    # risk factors present in this input, with their observed severity rate in the training data
    hour = time.hour
    checks = [
        (light == "Darkness - no lighting", "Darkness with no street lighting", train["Light_conditions"] == "Darkness - no lighting"),
        (int(n_veh) == 1, "Single-vehicle accident", train["Number_of_vehicles_involved"] == 1),
        (hour >= 21 or hour < 5, "Night-time (21:00 to 05:00)", train["Time_of_day"] == "Night"),
        (day in ("Saturday", "Sunday"), "Weekend", train["Day_of_week"].isin(["Saturday", "Sunday"])),
        (age == "Under 18", "Driver under 18", train["Age_band_of_driver"] == "Under 18"),
        (age == "Over 51", "Driver over 51", train["Age_band_of_driver"] == "Over 51"),
        (exp == "Below 1yr", "Less than 1 year driving experience", train["Driving_experience"] == "Below 1yr"),
        (collision == "Collision with pedestrians", "Pedestrian struck", train["Type_of_collision"] == "Collision with pedestrians"),
        (junction == "No junction", "Away from a junction", train["Types_of_Junction"] == "No junction"),
    ]
    present = [(label, rate(mask)) for on, label, mask in checks if on]
    present = sorted([p for p in present if p[1] > BASE_RATE], key=lambda p: -p[1])

    with right:
        shown_pct = dict(zip(CLASS_ORDER, pct_100(proba.values)))
        lanes = "".join(
            f'<div class="lane{" pick" if c == pred else ""}" style="flex:{shown_pct[c]} 1 0">'
            f'<div class="name">{SHORT[c]}</div><div class="val">{shown_pct[c]}%</div>'
            f'{"<span class=tag>Predicted</span>" if c == pred else ""}'
            f'<div class="edge" style="background:{SEV[c]}"></div></div>'
            for c in CLASS_ORDER)
        top = proba.idxmax()
        if top == pred:
            why = f"{SHORT[pred]} has the highest risk score."
        else:
            why = (f"{SHORT[top]} scores highest, but {mode} weights {SHORT[pred]} "
                   f"&times;{w[pred]:g}, so {SHORT[pred]} is predicted.")
        if present:
            rows = "".join(f'<div class="factor"><span>{html.escape(l)}</span>'
                           f'<span><b>{r:.1f}%</b> <small>serious or fatal</small></span></div>' for l, r in present)
        else:
            rows = '<p class="none">None of the high-risk conditions from the data are present.</p>'
        weights = f'Serious &times;{w["Serious Injury"]:g}, Fatal &times;{w["Fatal injury"]:g}'
        st.html(f"""
<div class="result" aria-live="polite">
  <h2 style="color:{SEV_TEXT[pred]}">{LABEL[pred]}</h2>
  <p class="meta">Predicted severity in <b>{mode}</b> mode. {why} It updates as you change any input.</p>
  <div class="carriageway" role="img" aria-label="Model risk scores: Slight {shown_pct['Slight Injury']}%, Serious {shown_pct['Serious Injury']}%, Fatal {shown_pct['Fatal injury']}%">{lanes}</div>
  <div class="legend"><span>Model risk scores per class (class-weighted forest)</span><span>{mode} weights: {weights}</span></div>
  <div class="factors">
    <h3>High-risk conditions in this accident</h3>
    {rows}
    <p class="note" style="margin-top:12px">Average across all training accidents: {BASE_RATE:.1f}% serious or fatal.
    Treat the prediction as a risk indicator, not a certainty.</p>
  </div>
</div>""")

# ================================================================ MODEL PERFORMANCE
def chart_head(title, sub):
    st.html(f'<p class="chart-title">{html.escape(title)}</p><p class="chart-sub">{html.escape(sub)}</p>')


def section(title):
    st.html('<div class="lane-rule"></div>')
    st.subheader(title)


with tab_perf:
    cv = report["cv"]

    def cvcell(m, metric, pct=True):
        mean, sd = cv.loc[metric, (m, "mean")], cv.loc[metric, (m, "std")]
        return f"{mean*100:.1f}% ± {sd*100:.1f}" if pct else f"{mean:.3f} ± {sd:.3f}"

    st.html(f'<p class="lead">Final model: a tuned Random Forest on 13 selected and 6 engineered features. '
            f'In <b>Balanced</b> mode it reaches <b>{cv.loc["accuracy", ("Balanced", "mean")]*100:.1f}% accuracy</b> and '
            f'<b>{cv.loc["macro F1", ("Balanced", "mean")]:.3f} macro F1</b>; in <b>Safety-first</b> mode it catches '
            f'<b>{cv.loc["recall Fatal", ("Safety-first", "mean")]*100:.0f}% of fatal accidents</b>. '
            f'Figures are grouped 5-fold cross-validation over all {report["n_train"]:,} labelled rows.</p>')

    section("Headline results: grouped 5-fold cross-validation")
    head = pd.DataFrame({m: {
        "Accuracy": cvcell(m, "accuracy"), "Macro F1": cvcell(m, "macro F1", False),
        "Balanced accuracy": cvcell(m, "balanced accuracy", False),
        "Recall: Slight": cvcell(m, "recall Slight"), "Recall: Serious": cvcell(m, "recall Serious"),
        "Recall: Fatal": cvcell(m, "recall Fatal"),
        "Weights (Serious, Fatal)": f'×{modes[m]["Serious Injury"]:g}, ×{modes[m]["Fatal injury"]:g}'}
        for m in modes}).T
    st.html(html_table(head, index_name="Mode"))
    fatal_sd = [cv.loc["recall Fatal", (m, "std")] * 100 for m in modes]
    st.caption(f"Fatal recall has a standard deviation of {min(fatal_sd):.0f} to {max(fatal_sd):.0f} percentage points "
               "across folds because each fold holds only about 16 fatal records.")
    if "evaluation_protocol" in report:
        st.caption("Internal evaluation: model settings were selected on development data. "
                   "Decision rules were fitted inside each outer training fold. "
                   "The comparison below also includes a fixed holdout excluded from model selection.")

    section("Every model compared on the held-out validation set")
    val = report["validation"].copy()
    nfat = report["val_counts"]["Fatal injury"]
    st.caption(f'{report["n_val"]:,} records, split by accident; {nfat} of them fatal, so one fatal case moves Fatal recall by '
               f'{100 / nfat:.0f} points. Always predicting "Slight" already scores 86% accuracy.')
    val = val.apply(pd.to_numeric, errors="coerce").rename(columns={
        "accuracy": "Accuracy", "precision (macro)": "Precision (macro)", "recall (macro)": "Recall (macro)",
        "F1 (macro)": "Macro F1", "recall Serious": "Recall: Serious", "recall Fatal": "Recall: Fatal",
        "balanced accuracy": "Balanced accuracy", "Fatal predicted": "Fatal predictions"},
        index={"Random Forest (13 features, tuned)": "RF tuned, selected + engineered features",
               "Logistic Regression": "Logistic Regression (class-weighted)",
               "Decision Tree": "Decision Tree (class-weighted)",
               "Random Forest": "Random Forest (class-weighted)"})
    pct_cols = ["Accuracy", "Recall (macro)", "Recall: Serious", "Recall: Fatal", "Balanced accuracy"]
    fmt = {c: "{:.1%}" for c in pct_cols if c in val}
    fmt.update({c: "{:.3f}" for c in ["Precision (macro)", "Macro F1"] if c in val})
    fmt["Fatal predictions"] = "{:.0f}"
    best_row = val["Macro F1"].idxmax()
    shown = pd.DataFrame({c: [("–" if pd.isna(v) else fmt.get(c, "{}").format(v)) for v in val[c]] for c in val.columns},
                         index=val.index)
    st.html(html_table(shown, highlight=(best_row, "Macro F1"), index_name="Model"))
    st.caption("Highlighted: best macro F1. Improved RF rows use the same 1,643-row holdout as the original models. "
               "See scripts/train_improved.py for the new training procedure.")

    section("Confusion matrices of the final model (validation set)")
    cms = st.columns(2, gap="large")
    for col, (m, cm) in zip(cms, report["confusion"].items()):
        head_row = "".join(f"<th>Predicted {SHORT[c]}</th>" for c in CLASS_ORDER)
        body = "".join(
            f"<tr><th>True {SHORT[t]} ({cm[i].sum():,})</th>"
            + "".join(f'<td class="{"hit" if i == j else ""}" style="color:{SEV_TEXT[t] if i == j else INK}">{cm[i][j]:,}</td>'
                      for j in range(3)) + "</tr>"
            for i, t in enumerate(CLASS_ORDER))
        col.html(f'<p class="group-name">{m} mode</p><div class="tbl-wrap"><table class="cm"><tr><th></th>{head_row}</tr>{body}</table></div>')

    section("Which inputs the model relies on")
    imp = report["importance"].rename("importance").reset_index().rename(columns={"index": "feature"})
    imp["label"] = imp["feature"].map(FEATURE_LABEL).fillna(imp["feature"])
    imp["top"] = imp["importance"].rank(ascending=False) <= 3
    with st.container(border=True, key="pnl_importance"):
        top_features = imp.nlargest(3, "importance")["label"].tolist()
        chart_head(", ".join(top_features) + " matter most",
                   "Drop in macro F1 when the feature is shuffled (permutation importance, validation set)")
        st.altair_chart(alt.Chart(imp).mark_bar(cornerRadiusEnd=2).encode(
            x=alt.X("importance:Q", title="Drop in macro F1"),
            y=alt.Y("label:N", sort="-x", title=None, axis=alt.Axis(labelLimit=260, labelOverlap=False)),
            color=alt.condition("datum.top", alt.value(ASPHALT), alt.value("#B9BDB5")),
            tooltip=[alt.Tooltip("label:N", title="Feature"), alt.Tooltip("importance:Q", format=".4f")],
        ).properties(height=alt.Step(24)), width="stretch")

# ================================================================ DATA INSIGHTS
with tab_data:
    counts = train[TARGET].value_counts().reindex(CLASS_ORDER)
    st.html(f'<p class="lead">The training data holds {len(train):,} accident records. '
            f'<b>{counts.iloc[0] / len(train):.1%} are Slight</b>, {counts.iloc[1] / len(train):.1%} Serious and only '
            f'{counts.iloc[2] / len(train):.1%} ({counts.iloc[2]}) Fatal, which is why accuracy alone is misleading. '
            f'Across all accidents {BASE_RATE:.1f}% are Serious or Fatal; the charts show which conditions push that up.</p>')

    factor_cols = {"Light conditions": "Light_conditions", "Number of vehicles": "Number_of_vehicles_involved",
                   "Time of day": "Time_of_day", "Driver age": "Age_band_of_driver", "Day of week": "Day_of_week",
                   "Junction type": "Types_of_Junction", "Driving experience": "Driving_experience",
                   "Type of collision": "Type_of_collision", "Weather": "Weather_conditions",
                   "Road surface": "Road_surface_conditions"}
    c1, c2 = st.columns([5, 7], gap="large")
    with c2:
        with st.container(border=True, key="pnl_condition"):
            factor = st.selectbox("Condition to inspect", list(factor_cols), index=0)
            col = factor_cols[factor]
            g = train.groupby(col)["Severe"].agg(["mean", "size"]).reset_index()
            g = g[(g["size"] >= 30) & (g[col].astype(str) != "Unknown")]
            g["pct"] = g["mean"] * 100
            g[col] = g[col].astype(str)
            g["above"] = g["pct"] > BASE_RATE + 3
            chart_head(f"Severity by {factor.lower()}",
                       f"% Serious or Fatal; dashed line = average {BASE_RATE:.1f}%; groups with 30+ accidents")
            bars = alt.Chart(g).mark_bar(cornerRadiusEnd=2).encode(
                x=alt.X("pct:Q", title="% Serious or Fatal", scale=alt.Scale(domain=[0, max(30, g["pct"].max() + 2)])),
                y=alt.Y(f"{col}:N", sort=g.sort_values("pct", ascending=False)[col].tolist(), title=None,
                        axis=alt.Axis(labelLimit=260, labelOverlap=False)),
                color=alt.condition("datum.above", alt.value(ASPHALT), alt.value("#B9BDB5")),
                tooltip=[alt.Tooltip(f"{col}:N", title=factor), alt.Tooltip("pct:Q", title="% serious or fatal", format=".1f"),
                         alt.Tooltip("size:Q", title="accidents")])
            avg = alt.Chart(pd.DataFrame({"pct": [BASE_RATE]})).mark_rule(strokeDash=[6, 5], strokeWidth=2,
                                                                         color=INK_2).encode(x="pct:Q")
            st.altair_chart(alt.layer(bars, avg).properties(height=alt.Step(34)), width="stretch")

    with c1:
        dist = counts.rename("accidents").rename_axis("severity").reset_index()
        dist["share"] = dist["accidents"] / dist["accidents"].sum()
        dist["label"] = dist["severity"].map(LABEL)
        dist_h = 34 * len(g) + 160      # match the condition panel (its bars + the selectbox)
        with st.container(border=True, key="pnl_distribution"):
            chart_head("86% of accidents are Slight", "Number of accidents per severity class (training data)")
            st.altair_chart(alt.Chart(dist).mark_bar(cornerRadiusEnd=2).encode(
                x=alt.X("accidents:Q", title="Accidents", axis=alt.Axis(tickCount=4)),
                y=alt.Y("label:N", sort=[LABEL[c] for c in CLASS_ORDER], title=None),
                color=alt.Color("severity:N", scale=alt.Scale(domain=CLASS_ORDER, range=[SEV[c] for c in CLASS_ORDER]), legend=None),
                tooltip=[alt.Tooltip("label:N", title="Severity"), "accidents", alt.Tooltip("share:Q", format=".1%")],
            ).properties(height=dist_h, padding={"left": 4, "right": 28, "top": 8, "bottom": 4}), width="stretch")

    h = train.groupby("Hour")["Severe"].agg(["mean", "size"]).reset_index()
    h["pct"] = h["mean"] * 100
    with st.container(border=True, key="pnl_hour"):
        chart_head("Most accidents happen at 17:00, but late-night accidents are the most severe",
                   "Grey bars: number of accidents. Red line: % Serious or Fatal (hours with few accidents, such as 03:00, are noisy)")
        base = alt.Chart(h).encode(x=alt.X("Hour:O", title="Hour of day", axis=alt.Axis(labelAngle=0)))
        vol = base.mark_bar(color="#D9DCD6", cornerRadiusEnd=2).encode(
            y=alt.Y("size:Q", title="Accidents"), tooltip=["Hour", alt.Tooltip("size:Q", title="accidents"),
                                                          alt.Tooltip("pct:Q", title="% serious or fatal", format=".1f")])
        sev = base.mark_line(color=SEV["Fatal injury"], strokeWidth=2,
                             point=alt.OverlayMarkDef(color=SEV["Fatal injury"], size=36)).encode(
            y=alt.Y("pct:Q", title="% Serious or Fatal", axis=alt.Axis(titleColor=SEV_TEXT["Fatal injury"])))
        st.altair_chart(alt.layer(vol, sev).resolve_scale(y="independent").properties(height=300), width="stretch")

    st.caption("Source: data/train.csv (Kaggle RTA dataset), cleaned with src/features.py.")
