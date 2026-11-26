---
name: Accident Severity Predictor
description: A road-accident severity predictor painted like the road it predicts on.
colors:
  asphalt: "#2B2D31"
  asphalt-lit: "#3A3D42"
  marking-yellow: "#F2C230"
  marking-tint: "#FBEFC4"
  reflective-white: "#F4F5F2"
  asphalt-text-muted: "#C4C7C2"
  concrete: "#EDEFEC"
  panel-white: "#FFFFFF"
  kerb: "#CFD3CE"
  chart-muted: "#B9BDB5"
  ink: "#1E2023"
  ink-muted: "#55595F"
  severity-slight: "#2E9E5B"
  severity-serious: "#E08A1E"
  severity-fatal: "#D2362B"
  severity-slight-text: "#23804A"
  severity-serious-text: "#A8620C"
  severity-fatal-text: "#C0302A"
typography:
  display:
    fontFamily: "Overpass, sans-serif"
    fontSize: "3.4rem"
    fontWeight: 800
    lineHeight: 1
    letterSpacing: "-0.02em"
  headline:
    fontFamily: "Overpass, sans-serif"
    fontSize: "2rem"
    fontWeight: 800
    lineHeight: 1.15
    letterSpacing: "-0.01em"
  figure:
    fontFamily: "Overpass, sans-serif"
    fontSize: "1.6rem"
    fontWeight: 800
    lineHeight: 1.2
    fontFeature: "tnum"
  title:
    fontFamily: "Overpass, sans-serif"
    fontSize: "1.05rem"
    fontWeight: 700
    lineHeight: 1.3
  body:
    fontFamily: "Overpass, sans-serif"
    fontSize: "1rem"
    fontWeight: 400
    lineHeight: 1.6
    fontFeature: "tnum"
  lead:
    fontFamily: "Overpass, sans-serif"
    fontSize: "1.1rem"
    fontWeight: 400
    lineHeight: 1.6
  table:
    fontFamily: "Overpass, sans-serif"
    fontSize: "0.95rem"
    fontWeight: 400
    fontFeature: "tnum"
  note:
    fontFamily: "Overpass, sans-serif"
    fontSize: "0.88rem"
    fontWeight: 400
  label:
    fontFamily: "Overpass, sans-serif"
    fontSize: "0.8rem"
    fontWeight: 700
    letterSpacing: "0.08em"
  tag:
    fontFamily: "Overpass, sans-serif"
    fontSize: "0.66rem"
    fontWeight: 800
    letterSpacing: "0.04em"
  code:
    fontFamily: "Overpass Mono, monospace"
    fontSize: "0.9rem"
    fontWeight: 400
rounded:
  tag: "2px"
  strip: "3px"
  base: "4px"
spacing:
  xs: "4px"
  sm: "8px"
  md: "12px"
  lg: "16px"
  xl: "22px"
  panel: "28px"
  lane-gap: "32px"
components:
  header-band:
    backgroundColor: "{colors.asphalt}"
    textColor: "{colors.reflective-white}"
    typography: "{typography.headline}"
    padding: "30px 0 18px"
  tab:
    backgroundColor: "{colors.asphalt}"
    textColor: "{colors.asphalt-text-muted}"
    padding: "4px 0 12px"
  tab-hover:
    textColor: "{colors.reflective-white}"
  tab-active:
    textColor: "{colors.marking-yellow}"
  mode-segment:
    backgroundColor: "{colors.panel-white}"
    textColor: "{colors.ink}"
    rounded: "{rounded.base}"
    padding: "0 20px"
    height: "42px"
  mode-segment-selected:
    backgroundColor: "{colors.asphalt}"
    textColor: "{colors.marking-yellow}"
    rounded: "{rounded.base}"
  input-group:
    backgroundColor: "{colors.panel-white}"
    rounded: "{rounded.base}"
  result-panel:
    backgroundColor: "{colors.panel-white}"
    textColor: "{colors.ink}"
    rounded: "{rounded.base}"
    padding: "26px 28px 24px"
  carriageway:
    backgroundColor: "{colors.asphalt}"
    textColor: "{colors.reflective-white}"
    rounded: "{rounded.strip}"
    height: "96px"
  carriageway-lane-predicted:
    backgroundColor: "{colors.asphalt-lit}"
    textColor: "{colors.reflective-white}"
  predicted-tag:
    backgroundColor: "{colors.marking-yellow}"
    textColor: "{colors.asphalt}"
    typography: "{typography.tag}"
    rounded: "{rounded.tag}"
    padding: "1px 5px 0"
  table-header:
    backgroundColor: "{colors.concrete}"
    textColor: "{colors.ink}"
    padding: "9px 12px"
  table-cell:
    backgroundColor: "{colors.panel-white}"
    textColor: "{colors.ink}"
    typography: "{typography.table}"
    padding: "9px 12px"
  table-cell-best:
    backgroundColor: "{colors.marking-tint}"
    textColor: "{colors.ink}"
---

# Design System: Accident Severity Predictor

## Overview

**Creative North Star: "Carriageway"**

The app is painted like the road it predicts on. An asphalt band carries the product name and the tabs, a dashed marking-yellow lane rule runs beneath it, and the working ground below is pale concrete with white panels bordered in kerb grey. The signature is the carriageway strip: the three severity probabilities drawn as lanes of a road, split by dashed white lane lines, each lane carrying a coloured edge line in its severity colour. Everything is flat paint. Depth comes from the difference between asphalt, concrete and white, never from light or blur.

Density is that of an instrument panel read from a classroom projector: large predicted class, numbers in tabular figures, short sentences, and every metric for every model in one table rather than spread across tiles. The type is Overpass, a descendant of the Highway Gothic road-sign lettering, set heavy for anything that must be read from the back of a room.

Severity colour is reserved. Green, amber and red appear only where they mean Slight, Serious or Fatal; the interface chrome is asphalt, white and marking yellow.

**Key Characteristics:**
- Asphalt shell (header band and tab bar) bled to the full viewport width over a concrete working ground.
- Marking yellow is the one interactive accent: active tab, selected mode, focus ring, text selection, lane-dash rules, the Predicted tag.
- Probabilities as a carriageway of lanes with dashed white dividers and severity edge lines.
- Flat paint only: hairline kerb borders and hard-stop dash patterns, no shadows, glass or colour blends.
- One typeface family, Overpass, with tabular figures everywhere.

## Colors

A road-paint palette: dark asphalt, thermoplastic yellow, retroreflective white and concrete greys, plus three severity colours that carry meaning and nothing else.

### Primary
- **Asphalt** (asphalt): the shell. Header band, tab bar, the carriageway strip, the selected mode segment, and emphasised bars in charts (top features, above-average conditions). Also Streamlit's primary colour, so native controls (focused select borders, checkbox fills) speak asphalt.
- **Lit Asphalt** (asphalt-lit): the predicted lane in the carriageway, a slightly lighter patch of road under the chosen class.
- **Marking Yellow** (marking-yellow): thermoplastic road marking. The active tab label and its 4px underline, the selected mode segment's text, the 2px focus ring, text selection, the lane-dash rules and the Predicted tag. It is always paint on asphalt or an outline; it is never body text on a light ground.
- **Marking Tint** (marking-tint): a pale wash of the marking used for the single best value in a comparison table.

### Secondary
- **Slight / Serious / Fatal** (severity-slight, severity-serious, severity-fatal): fills and lines. Carriageway edge lines, the severity distribution bars, the severity line on the hour chart.
- **Slight / Serious / Fatal text** (severity-slight-text, severity-serious-text, severity-fatal-text): the darker text variants used whenever a severity is written on white: the predicted class headline, the diagonal of a confusion matrix, a chart axis title tied to the severity line.

### Neutral
- **Retroreflective White** (reflective-white): text and lane dividers on asphalt.
- **Asphalt Muted Text** (asphalt-text-muted): inactive tab labels on asphalt.
- **Concrete** (concrete): the page ground and table header cells.
- **Panel White** (panel-white): input groups, the result panel, chart panels, table bodies, chart backgrounds.
- **Kerb** (kerb): 1px borders on panels, table cells and mode segments; dashed dividers between factor rows; chart axis domains.
- **Chart Muted** (chart-muted): the de-emphasised bars in a bar chart, against asphalt for the emphasised ones.
- **Ink** (ink): body text and numbers on light grounds.
- **Ink Muted** (ink-muted): secondary text: group labels, chart subtitles, legends, notes, axis labels, the average reference line.

### Named Rules
**The Severity Means Severity Rule.** Green, amber and red appear only to encode Slight, Serious and Fatal. They never mark success, warning or error states in the interface, and never decorate.

**The Text Variant Rule.** A severity written as text on white uses its text variant (severity-*-text); the brighter fill variant is for edge lines, bars and marks only.

**The Paint On Road Rule.** Marking yellow is applied as paint: on asphalt, as an outline, as a dash, or as a tag. It is not a text colour on concrete or white.

## Typography

**Display Font:** Overpass (self-hosted variable woff2, weights 100 to 900, with sans-serif)
**Body Font:** Overpass
**Label/Mono Font:** Overpass Mono (self-hosted, weights 300 to 700), configured as the code font only

**Character:** One road-sign family does everything. Heavy weights (800) carry what must read from across a room; regular weights carry explanation. Numbers are set in Overpass with tabular figures (`font-variant-numeric: tabular-nums` applied globally), not in the mono, so percentages align in tables and lanes without a change of voice.

### Hierarchy
- **Display** (800, 3.4rem, line-height 1, -0.02em): the predicted class in the result panel, coloured with its severity text variant. One per screen.
- **Headline** (800, 2rem, line-height 1.15, -0.01em): the product name in the asphalt header band.
- **Figure** (800, 1.6rem, line-height 1.2, tabular): the probability percentage inside each carriageway lane.
- **Section** (Streamlit subheader, Overpass): section titles on the Model performance tab, each preceded by a lane-dash rule.
- **Title** (700, 1.05rem, line-height 1.3): chart titles, written as the finding ("86% of accidents are Slight"); the factors heading uses 700 at 1rem.
- **Body** (400, 1rem): explanatory text; lead paragraphs at 1.1rem capped at 72ch.
- **Table** (400, 0.95rem, tabular): numeric tables; header cells 700, row labels 600, the best value 800.
- **Note** (400, 0.85 to 0.9rem, ink-muted): chart subtitles, legends, captions and caveats.
- **Label** (700, 0.8rem, 0.08em, uppercase, ink-muted): the name of an input group ("When", "Conditions") or of a data block (a confusion matrix's mode). It is the first line of its panel, not a prefix to a heading.
- **Tag** (800, 0.66rem, 0.04em, uppercase): the Predicted tag in the carriageway.

### Named Rules
**The One Family Rule.** All type is Overpass. Overpass Mono is reserved for code, not for figures.

**The Finding As Title Rule.** A chart title states what the chart shows ("Junction type, day of week and hour of day matter most"); the subtitle states the measure and the method.

## Layout

The page is a 1320px maximum container on the concrete ground. The header band and tab bar bleed to the full viewport width, with their content inset to align with a centred 1160px measure (`max(1rem, 50vw - 580px)` side padding). The header has no top gap: the asphalt starts at the top edge.

The Predict tab is a two-column split at 5/12 and 7/12 with a large gap: inputs on the left (mode selector, then three stacked white input groups, each a two-column grid of controls), the result panel on the right. Data insights uses the same 5/7 split for its two fixed-height (430px) chart panels, followed by a full-width panel. Model performance is a single column of sections, each opened by a lane-dash rule and a subheader, with confusion matrices in two equal columns.

Tab panels start 28px below the tab bar. Tabs are spaced 32px apart. Inside the result panel, rhythm steps through 10px (headline to meta), 22px (meta to strip, strip to factors), 16px (factors divider to heading) and 7px row padding.

On mobile every column stacks to one, the tab bar scrolls horizontally if needed, the header text wraps, and the lane-dash rule keeps its fixed dash length so it reads as fewer, equal dashes.

## Elevation & Depth

The system is flat. There are no drop shadows, no blur, no glass and no colour gradients. Depth is tonal: asphalt sits above concrete, white panels sit on concrete separated by a 1px kerb border, and the predicted lane is a lighter patch of asphalt. The only box-shadow in the build is an inset 4px marking-yellow underline on the active tab, which is a painted line, not elevation.

### Named Rules
**The Flat Paint Rule.** Surfaces are painted, not lit. Hard-stop patterns (the lane-dash rule is a repeating hard-stop stripe) are paint and belong to the world; smooth blends between colours do not.

## Shapes

Corners are barely softened: 4px on panels, inputs and mode segments (Streamlit's base radius), 3px on the carriageway strip, 2px on the Predicted tag and on bar ends in charts. Lines carry the world: 1px solid kerb borders, 1px dashed kerb dividers between factor rows, 4px dashed white lane dividers, 5px and 4px dashed yellow lane rules, and 9px solid severity edge lines at the foot of each lane. The favicon repeats the motif: three yellow centre-line dashes on an asphalt tile.

## Components

### Header Band
Full-bleed asphalt with the product name (headline, reflective white), a one-line subtitle in a lighter grey, and a 5px lane-dash rule (56px yellow dash, 36px gap) 22px below the text.

### Tabs
Lanes on the asphalt, continuous with the header band. Labels are Overpass 600 at 1rem in asphalt-text-muted, brightening to reflective white on hover. The active tab is marking yellow with a 4px yellow underline. No borders, no pill backgrounds.

### Mode Selector
A segmented control of two segments (Balanced, Safety-first), 42px tall with 20px side padding. Unselected: white with kerb border, ink text 600. Selected: painted asphalt with marking-yellow text at 700. Hover underlines the label (3px offset). A help tooltip explains the trade-off.

### Input Groups
White bordered containers on concrete, each opening with a group label and holding Streamlit's native selects, time and number inputs in a two-column grid. Controls keep Streamlit's own shape (4px radius, kerb border); focus shows the asphalt primary border and the 2px marking-yellow focus ring.

### Result Panel
A white panel (kerb border, 4px radius, 26px/28px padding) holding the predicted class at display size in its severity text colour, a meta sentence that explains the mode's effect, the carriageway strip with its legend row, and the list of high-risk conditions present in the input. It is an `aria-live` region; it updates on every input change with no Predict button.

### Carriageway Strip (signature)
The probabilities as a road. An asphalt strip (min 96px tall, 3px radius) split into lanes whose widths are proportional to whole-percent shares that sum to 100. Lanes are separated by 4px dashed reflective-white lines; each lane shows its short class name (600) and percentage (figure), and sits on a 9px edge line in its severity fill colour. The predicted lane is lit asphalt and carries the Predicted tag. A legend row beneath names the measure on the left and the mode's weights on the right.

### Factor Rows
A two-column grid row: the condition on the left, its observed serious-or-fatal rate (bold) and a small muted unit on the right, divided by 1px dashed kerb lines. Introduced by a solid kerb rule and a 700 heading; closed by a muted note with the base rate.

### Numeric Tables
Every model or mode in one table: white body, concrete header row, 1px kerb grid on every cell, 9px by 12px cell padding, numbers right-aligned in tabular figures, row labels left-aligned at 600. The single best value is marked with the marking tint and weight 800. Confusion matrices use the same grid with the diagonal in the row's severity text colour at 700. Tables scroll horizontally inside their wrapper on narrow screens.

### Lane-Dash Rule
A 4px dashed marking-yellow rule (40px dash, 26px gap) that opens each section, reusing the header's lane marking at a smaller scale.

### Charts
Altair with a registered road theme: Overpass, white background, no view stroke, ink-muted axis labels and titles at 12px, kerb domain and ticks, light gridlines. Bars are horizontal with 2px rounded ends; emphasis is asphalt against chart-muted, and severity colours appear only when the bars are severity classes. Reference lines are dashed (6/5) in ink-muted.

## Do's and Don'ts

### Do:
- **Do** keep the shell asphalt and the working ground concrete, with content on white panels bordered 1px in kerb.
- **Do** use marking yellow for the single active or selected state on any control, and for the 2px focus ring.
- **Do** draw class probabilities as the carriageway: dashed white lane lines, severity edge lines, the predicted lane lit.
- **Do** write a severity on white in its text variant, and use the fill variant only for lines, bars and marks.
- **Do** set every number in tabular figures and right-align numeric table columns.
- **Do** put every metric for every model in one table and mark the best value with the marking tint.
- **Do** title charts with the finding and subtitle them with the measure.

### Don't:
- **Don't** use green, amber or red for anything other than Slight, Serious and Fatal.
- **Don't** add drop shadows, glass, blur or smooth colour gradients; hard-stop dash patterns are the only patterned paint.
- **Don't** return to the default Streamlit look: white page, sidebar form, emoji headers, metric tiles.
- **Don't** turn the app into a dark neon ML dashboard; asphalt is the shell, not the page.
- **Don't** set marking yellow as text on concrete or white.
- **Don't** place an uppercase label above a heading as a kicker; the group label names a panel of controls or data and is that panel's only title.
