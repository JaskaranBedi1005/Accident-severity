---
version: 1
slug: "app-py"
primary_target: "app.py"
related_targets: []
---

# Surface: Streamlit app (app.py)

Mode: Operate. Audience: student team presenting live to faculty examiners in a viva, laptop mirrored to a classroom projector (lights on). Task: enter accident conditions, read the predicted severity and why; show model performance and data insights on request. Constraint: Streamlit widgets (standard controls), local only, must never error during a demo.

## Direction contract

THESIS: The app is painted like the road it predicts on. It refuses the default Streamlit look (white page, sidebar form, emoji headers, metric tiles) and the dark neon ML dashboard.

OWN-WORLD: Asphalt charcoal #2B2D31 shell (header band, tab bar), thermoplastic marking yellow #F2C230 for active tab, mode selection and the lane-dash rule, retroreflective white #F4F5F2 text on asphalt, pale concrete #EDEFEC working ground, white input panels with 1px concrete-grey borders, severity states green #2E9E5B / amber #E08A1E / red #D2362B used only where they mean severity. Overpass (Highway Gothic lineage) for all type, Overpass Mono for numbers. Flat colour only: no gradients, glass or drop shadows.

STORY: The examiner sees the predicted severity and its probabilities beside the inputs, changes a condition and watches the result update instantly, switches mode to see the precision/recall trade-off, then opens Model performance and Data insights tabs for the honest numbers.

FIRST VIEWPORT: Asphalt header (product name, one-line subtitle, yellow lane-dash rule beneath). Tabs Predict / Model performance / Data insights. Predict: left column 5/12 = mode selector + three input groups (When; Conditions; Accident & driver); right column 7/12 = result panel: predicted class at display size in its severity colour, the carriageway strip (three probability lanes split by dashed white lane lines on asphalt, each lane with a colour edge line), the mode's weights note, and the top risk factors present in the input.

FORM: grounded candidate 4 of 7 (road markings and kerb paint), seed:6c3fc5d8aa9e698f. Signature move: probabilities drawn as a carriageway with dashed lane dividers. Raises: live remap (no Predict button) from variable-font-specimen; flat colour only from zoo map; importance encoded by bar length on a fixed ramp from star atlas; every metric for every model in one table from doujin catalog.

FINISH: unreviewed and undocumented is unfinished; this build ends with the finish review, the verdict, DESIGN.md, and every shipping raster carrying its provenance
