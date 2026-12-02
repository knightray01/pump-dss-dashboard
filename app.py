"""
Water Pump Maintenance Decision Support System (DSS) -- Final Dashboard
=========================================================================
Base method reproduced from: Pathak & Shalini (2023), "Predicting Water
Pump Status Using Attentive Tabular Learning" (arXiv:2304.03969).

WHAT IS REPRODUCED FROM THE PAPER:
  - The prediction task itself (3-class pump status classification)
  - The dataset (DrivenData "Pump it Up")
  - The class-imbalance problem the paper's method (TabNet + Focal Loss)
    was designed to address

WHAT IS THIS PROJECT'S OWN EXTENSION (not in the original paper):
  1. Per-class evaluation (the paper only reports overall accuracy)
  2. A second, simpler baseline (Decision Tree, weighted + unweighted) to
     test whether the model complexity is actually earning anything
  3. AHP-based, consistency-checked maintenance priority ranking
  4. A cost-policy comparison (predictive/triage vs. blanket replacement)
  5. A live current-data tab (WPdx API) addressing the aging-dataset issue
  6. A predicted-vs-actual overlay, kept as a one-time historical validation
     check (ground truth happens to be available in this dataset)
  7. A simple automatic regional risk-spike flag ("Regions to watch")
  8. The explicit decision chain: dashboard viewer -> prioritized list ->
     field technician dispatch -> repair/defer decision
  9. Leakage-safe (out-of-fold) scoring: every predicted_status and
     needs_repair_confidence value shown anywhere in this dashboard comes
     from 5-fold stratified cross-validation, not from a model scored on
     the same rows it was trained on.
 10. Class-imbalance-aware training for the primary model itself, not just
     a citation: XGBoost is trained with balanced sample weights
     (sklearn's compute_sample_weight), and evaluated against its own
     unweighted version so the fix is a measured, in-pipeline comparison
     rather than an assertion. (Earlier drafts of this dashboard trained
     XGBoost unweighted and only applied class balancing to the Decision
     Tree baseline -- that mismatch is fixed here: see Data & Methodology.)
 11. A regional/district strategy comparison, extending the national
     triage-vs-blanket-replacement cost comparison down to each
     administrative unit (region or district/LGA) -- because a policy that
     is cheaper nationally in aggregate can still be the wrong call for a
     specific district with few flagged pumps, or the right call for one
     with many.

NAVIGATION DESIGN NOTE: "Model Performance" is intentionally NOT a top-level
page. It is supplementary/diagnostic information (which model to trust, and
why) rather than something an operations manager opens day to day -- it
lives inside Data & Methodology, where the audience for it (you, a reviewer,
an auditor) actually looks.

Run with:  streamlit run app.py
Needs training_set_values.csv and training_set_labels.csv in the same folder.
"""

import streamlit as st
import pandas as pd
import numpy as np
import io
import zipfile
import requests
from datetime import datetime, timezone
import plotly.express as px
import plotly.graph_objects as go
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import classification_report, accuracy_score
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier
import folium
from folium.plugins import MarkerCluster
from streamlit_folium import st_folium

# ============================================================
# CONSTANTS
# ============================================================

STATUS_COLORS = {
    "functional": "green",
    "functional needs repair": "orange",
    "non functional": "red",
}
STATUS_ICONS = {
    "functional": "ok-sign",
    "functional needs repair": "wrench",
    "non functional": "remove-sign",
}
COLOR_EMOJI = {"green": "🟢", "orange": "🟠", "red": "🔴"}

PLAIN_LABELS = {
    "id": "Pump ID",
    "region": "Region",
    "population": "Population Served",
    "construction_year": "Year Built",
    "needs_repair_confidence": "Est. Likelihood of Needing Repair",
    "ahp_priority_score": "Priority Score",
    "predicted_status": "Predicted Status",
    "actual_status": "Recorded Status (historical)",
}

# Risk-level bands derived from model confidence -- kept SEPARATE from the
# raw predicted class: "working status" and "how urgent" are two different
# questions and should never collapse into one indicator.
def risk_level(confidence):
    if confidence >= 0.66:
        return "Critical"
    elif confidence >= 0.40:
        return "High"
    elif confidence >= 0.15:
        return "Monitor"
    return "Low"

RISK_COLORS = {"Critical": "red", "High": "orange", "Monitor": "#E8C547", "Low": "green"}

# Qualitative, colorblind-friendlier palette for distinguishing an arbitrary
# number of districts/segments on the Travel & Logistics map (one color per
# district, cycled if a selection has more districts than colors here).
SEGMENT_COLOR_PALETTE = [
    "#247BA0", "#B8862E", "#2A8C82", "#C0392B", "#6C5B7B",
    "#2ECC71", "#8E44AD", "#D35400", "#16A085", "#34495E",
]
RISK_EMOJI = {"Critical": "🔴", "High": "🟠", "Monitor": "🟡", "Low": "🟢"}

FEATURES = [
    "extraction_type", "quantity", "waterpoint_type", "population",
    "region", "longitude", "latitude", "construction_year",
]
CATEGORICAL = ["extraction_type", "quantity", "waterpoint_type", "region"]
TARGET = "status_group"

# Administrative-unit columns carried through purely as METADATA for the
# regional/district strategy comparison (Cost & Capacity Scenario) and
# regional grouping elsewhere -- not fed to the model. "lga" (Local
# Government Authority) is Tanzania's district-equivalent administrative
# tier below region; kept separate from FEATURES/CATEGORICAL above since it
# has far too many distinct values to label-encode usefully as a model
# input without a much larger dataset than this one.
GEO_LEVELS = {"Region": "region", "District (LGA)": "lga"}

# ============================================================
# AHP (Analytic Hierarchy Process) -- derived transparently in code, not
# hardcoded. Only TWO criteria are weighted here: population and age.
# "needs_repair_confidence" (the model's own prediction confidence) was
# deliberately left OUT of this matrix. An earlier version weighted it as a
# third criterion, but confidence and the "needs repair" filter it's
# combined with both come from the same underlying model inference on the
# same pump -- weighting them as if they were independent evidence would
# double-count a single signal. Confidence is still shown to the user (see
# the Maintenance Worklist), just not scored into the priority ranking.
# The one judgment below -- Population judged moderately more important
# than Age (Saaty value 3) -- is the same judgment that was already in the
# original 3-criterion matrix; only the Confidence row/column was removed.
# This is still a SUBJECTIVE judgment call -- AHP does not claim to remove
# that subjectivity, only to make it explicit and internally consistent
# (see the consistency ratio below, and the sensitivity analysis on
# Data & Methodology for how the final ranking holds up under alternative,
# equally defensible judgments).
AHP_CRITERIA = ["population", "age"]
AHP_PAIRWISE_MATRIX = np.array([
    [1,    3],    # Population vs [Population, Age]
    [1/3,  1],    # Age        vs [Population, Age]
])
AHP_RANDOM_INDEX = {1: 0.0, 2: 0.0, 3: 0.58, 4: 0.90, 5: 1.12,
                    6: 1.24, 7: 1.32, 8: 1.41, 9: 1.45, 10: 1.49}


def derive_ahp_weights(matrix):
    """Derives AHP priority weights from a pairwise comparison matrix using
    Saaty's normalize-columns-then-average-rows method, plus the standard
    consistency ratio (CR) check. Returns (weights_dict, consistency_ratio).
    CR < 0.10 means the judgments don't logically contradict each other --
    it does NOT mean the judgments are objectively correct or unbiased."""
    n = matrix.shape[0]
    normalized = matrix / matrix.sum(axis=0)
    weights = normalized.mean(axis=1)

    weighted_sum = matrix @ weights
    lambda_max = (weighted_sum / weights).mean()
    ci = (lambda_max - n) / (n - 1)
    ri = AHP_RANDOM_INDEX.get(n, 1.49)
    cr = ci / ri if ri > 0 else 0.0
    return dict(zip(AHP_CRITERIA, weights)), cr


AHP_WEIGHTS, AHP_CONSISTENCY_RATIO = derive_ahp_weights(AHP_PAIRWISE_MATRIX)

# Default illustrative cost assumptions -- used ONLY on the Cost & Capacity
# Scenario page, where the assumptions are visible and adjustable. Not
# surfaced as a headline number anywhere else (see redesign notes).
#
# Replacement cost is NOT flat across pump types. Earlier versions of this
# dashboard used a single $1,500 replacement figure for every pump
# regardless of what it actually was. That number doesn't match any
# published Tanzania cost benchmark: a full borehole-with-handpump
# installation in Tanzania is documented at ~$6,000 (Baumann et al.
# 2004/2005, the cost basis used in Tanzania's own National Rural Water
# Supply and Sanitation Programme budget; corroborated by IWMI's 2018
# Groundwater Africa country report, which also gives ~$12,000 for a
# mechanised/motorized system). Repair cost is left at $50, which is
# consistent with a standard handpump spare-parts kit (~$8.70, UNICEF
# Supply Catalogue) plus mechanic labor/callout.
#
# This dataset's own `extraction_type` column (already a model feature,
# already present on every row) is enough to tell a handpump from a
# motorized/mechanized extraction method without needing any new data --
# see EXTRACTION_TYPE_TIER below.
DEFAULT_COST_REPAIR = 50
DEFAULT_COST_REPLACE = 1500  # fallback for "other/unclassified" extraction types only
DEFAULT_COST_REPLACE_HANDPUMP = 6000
DEFAULT_COST_REPLACE_MOTORIZED = 12000

# Tier lookup built from this dataset's own extraction_type values (see
# EXTRACTION_TYPE_TIER construction below) -- "handpump" and "motorpump"
# mirror the dataset's own extraction_type_class groupings, which is the
# source-provided distinction this mapping is built on. Gravity-fed and
# wind-powered schemes are deliberately left in "other": no Tanzania-specific
# replacement-cost benchmark was found for those during this round of
# research, so they fall back to the flat, clearly-labeled placeholder
# rather than being assigned an unsupported number.
_HANDPUMP_EXTRACTION_TYPES = {
    "afridev", "india mark ii", "india mark iii", "nira/tanira", "swn 80",
    "walimi", "other - rope pump", "other - play pump", "other - swn 81",
    "other - mkulima/shinyanga",
}
_MOTORIZED_EXTRACTION_TYPES = {"submersible", "mono", "ksb", "cemo", "climax"}


def extraction_tier(extraction_type):
    """Bucket a raw extraction_type value into the cost tier it belongs to."""
    et = str(extraction_type).strip().lower()
    if et in _HANDPUMP_EXTRACTION_TYPES:
        return "handpump"
    if et in _MOTORIZED_EXTRACTION_TYPES:
        return "motorized"
    return "other"


def replacement_cost_series(extraction_type_col, cost_handpump, cost_motorized, cost_other):
    """Vectorized per-row replacement cost based on extraction_type tier."""
    tiers = extraction_type_col.map(extraction_tier)
    return tiers.map({
        "handpump": cost_handpump,
        "motorized": cost_motorized,
        "other": cost_other,
    })

# ------------------------------------------------------------
# TRAVEL & LOGISTICS (Cost & Capacity Scenario -- regional section)
# ------------------------------------------------------------
# The dataset has no real road-network data for rural Tanzania, so travel
# distance is approximated with the haversine (straight-line / "as the crow
# flies") distance between pump coordinates -- a standard proxy in
# field-service and logistics literature when road-network data isn't
# available. This is explicitly surfaced to the user as an approximation,
# not presented as a routed driving distance.
EARTH_RADIUS_KM = 6371.0
# ~3% of records in this dataset carry placeholder (0, 0) coordinates
# (an artifact of the source data, not a real location). Longitude is the
# more reliable placeholder signal here: every real pump in Tanzania has
# longitude > 1, so anything at or near 0 is a placeholder, not a pump that
# genuinely sits on the equator/prime meridian.
MIN_VALID_LONGITUDE = 1.0
DEFAULT_TRAVEL_SPEED_KMH = 25  # unpaved/rural road average, editable in the UI
DEFAULT_COST_PER_KM = 0.40     # vehicle + fuel, editable in the UI

# Straight-line (haversine) distance understates real road distance -- a
# road is never perfectly straight between two points. Published rural
# African road-circuity estimates (actual road distance / straight-line
# distance) typically fall in the 1.2-1.5x range. This is still a proxy,
# not a routed network -- no real road-network dataset for rural Tanzania
# was used here -- but a disclosed, literature-grounded multiplier is a
# better-calibrated proxy than uncorrected haversine distance on its own.
DEFAULT_ROAD_CIRCUITY_FACTOR = 1.35


def haversine_km(lat1, lon1, lat2, lon2):
    """Great-circle distance in km between two (lat, lon) points in degrees."""
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat, dlon = lat2 - lat1, lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(a))


def nearest_neighbor_route(points_df):
    """Greedy nearest-neighbor TSP heuristic for a single crew visiting every
    pump in points_df exactly once. Not an optimal route -- a fast, standard,
    explainable approximation appropriate for a planning-scenario dashboard,
    not a production dispatch system. Starts from the northernmost pump
    (an arbitrary but reproducible choice standing in for "the crew's base").
    Returns (ordered_ids, ordered_lats, ordered_lons, leg_distances_km).
    """
    pts = points_df.copy().reset_index(drop=True)
    remaining = pts.copy()
    start_idx = remaining["latitude"].idxmax()
    order = [start_idx]
    current = remaining.loc[start_idx]
    remaining = remaining.drop(index=start_idx)

    while len(remaining):
        dists = haversine_km(current["latitude"], current["longitude"],
                              remaining["latitude"].values, remaining["longitude"].values)
        nearest_pos = np.argmin(dists)
        nearest_idx = remaining.index[nearest_pos]
        order.append(nearest_idx)
        current = remaining.loc[nearest_idx]
        remaining = remaining.drop(index=nearest_idx)

    ordered = pts.loc[order].reset_index(drop=True)
    leg_distances = [0.0]
    for i in range(1, len(ordered)):
        leg_distances.append(haversine_km(
            ordered.loc[i - 1, "latitude"], ordered.loc[i - 1, "longitude"],
            ordered.loc[i, "latitude"], ordered.loc[i, "longitude"],
        ))
    return ordered, leg_distances


WPDX_BASE_URL = "https://data.waterpointdata.org/resource/jfkt-jmqa.json"

st.set_page_config(page_title="Pump Maintenance DSS", layout="wide", page_icon="💧")

# ============================================================
# VISUAL DESIGN SYSTEM
# ============================================================
st.markdown(
    """
    <style>
    :root {
        --navy: #17324D;
        --blue: #276A8C;
        --teal: #2A8C82;
        --amber: #B8862E;
        --red: #B94A48;
        --slate: #5B6B78;
        --ink: #243746;
        --muted: #6B7785;
        --line: #E3E9EE;
        --line-strong: #CBD5DD;
        --canvas: #F2F5F7;
        --card: #FFFFFF;
        --radius: 10px;
        --radius-sm: 7px;
        --shadow: 0 1px 3px rgba(23,50,77,0.06), 0 1px 2px rgba(23,50,77,0.04);
    }

    /* ---------- Base page ---------- */
    html, body, .stApp { background: var(--canvas); color: var(--ink); }
    [data-testid="stHeader"] { background: rgba(242,245,247,0.92); }
    [data-testid="stAppViewContainer"] .main .block-container { padding-top: 1.6rem; max-width: 1280px; }

    /* ---------- Sidebar ---------- */
    [data-testid="stSidebar"] {
        background: #FFFFFF;
        border-right: 1px solid var(--line);
    }
    [data-testid="stSidebar"] > div:first-child { padding-top: 1.2rem; padding-left: 0.4rem; padding-right: 0.4rem; }
    [data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3 {
        font-size: 0.72rem !important; font-weight: 700 !important; letter-spacing: 0.09em;
        text-transform: uppercase; color: var(--muted) !important; margin: 1.1rem 0 0.35rem 0.6rem;
    }
    /* Sidebar nav (radio) styled as a proper vertical nav list, not bare dots */
    [data-testid="stSidebar"] .stRadio > div { gap: 2px; }
    [data-testid="stSidebar"] .stRadio label {
        padding: 0.5rem 0.7rem; font-size: 0.9rem; font-weight: 500; color: var(--ink);
        border-radius: var(--radius-sm); width: 100%; margin: 0; transition: background 0.12s ease;
    }
    [data-testid="stSidebar"] .stRadio label:hover { background: var(--canvas); }
    [data-testid="stSidebar"] .stRadio label[data-checked="true"],
    [data-testid="stSidebar"] .stRadio [aria-checked="true"] + div label,
    [data-testid="stSidebar"] .stRadio div:has(input:checked) label {
        background: #EAF1F5; color: var(--blue); font-weight: 700;
        box-shadow: inset 3px 0 0 var(--blue);
    }
    [data-testid="stSidebar"] .stRadio input { display: none; }
    [data-testid="stSidebar"] [role="radiogroup"] > label {
        padding: 0.5rem 0.7rem; border-radius: var(--radius-sm); margin-bottom: 1px;
    }
    [data-testid="stSidebar"] [role="radiogroup"] > label:hover { background: var(--canvas); }
    [data-testid="stSidebar"] .stCaption, [data-testid="stSidebar"] small {
        color: var(--muted) !important; font-size: 0.74rem !important;
    }

    /* ---------- Headings ---------- */
    h1, h2, h3 { color: var(--navy) !important; letter-spacing: -0.02em; font-family: -apple-system, "Segoe UI", sans-serif; }
    h1 { font-size: 1.9rem !important; font-weight: 750 !important; margin-bottom: 0.2rem !important; }
    h2 { font-size: 1.28rem !important; font-weight: 650 !important; margin-top: 1.4rem !important; }
    h3 { font-size: 1.04rem !important; font-weight: 650 !important; }
    p, label, .stMarkdown, [data-testid="stCaptionContainer"] { color: var(--ink); }
    [data-testid="stCaptionContainer"], .stCaption { color: var(--muted) !important; font-size: 0.86rem !important; line-height: 1.5; }

    /* ---------- Metrics ---------- */
    [data-testid="stMetric"] {
        background: var(--card); border: 1px solid var(--line); border-radius: var(--radius);
        padding: 14px 18px; box-shadow: var(--shadow);
    }
    [data-testid="stMetricLabel"] { color: var(--muted) !important; font-size: 0.8rem !important; font-weight: 600; }
    [data-testid="stMetricValue"] { color: var(--navy) !important; font-weight: 750; font-size: 1.7rem !important; }

    div[data-testid="stVerticalBlockBorderWrapper"] {
        border: 1px solid var(--line); border-radius: var(--radius);
        box-shadow: var(--shadow); background: var(--card);
    }

    /* ---------- Dataframes / tables: force light theme regardless of client dark-mode ---------- */
    [data-testid="stDataFrame"] {
        border: 1px solid var(--line); border-radius: var(--radius-sm); overflow: hidden;
        box-shadow: var(--shadow);
    }
    [data-testid="stDataFrame"] * { color: var(--ink) !important; }
    [data-testid="stDataFrame"] [role="columnheader"] {
        background: var(--navy) !important; color: #FFFFFF !important; font-weight: 600 !important;
    }
    [data-testid="stDataFrame"] [role="columnheader"] * { color: #FFFFFF !important; }
    [data-testid="stDataFrame"] [role="row"] { background: var(--card) !important; }
    [data-testid="stDataFrame"] [role="row"]:nth-child(even) { background: #F7F9FA !important; }
    [data-testid="stDataFrame"] canvas { filter: none !important; }

    /* ---------- Buttons ---------- */
    .stButton button, .stDownloadButton button {
        border-radius: var(--radius-sm); font-weight: 600; border: 1px solid var(--line-strong);
        background: var(--card); color: var(--navy); padding: 0.45rem 1rem; transition: all 0.12s ease;
    }
    .stButton button:hover, .stDownloadButton button:hover {
        border-color: var(--blue); color: var(--blue); background: #F5F9FB;
    }
    .stButton button[kind="primary"] { background: var(--blue); color: #FFFFFF; border-color: var(--blue); }

    /* ---------- Alerts ---------- */
    [data-testid="stAlert"] { border-radius: var(--radius-sm); border: 1px solid transparent; }
    hr { border-color: var(--line); margin: 1.1rem 0; }

    /* ---------- Expanders ("What is this for?") ---------- */
    [data-testid="stExpander"] {
        border: 1px solid var(--line) !important; border-radius: var(--radius-sm) !important;
        background: var(--card); box-shadow: none;
    }
    [data-testid="stExpander"] summary {
        font-weight: 600; font-size: 0.88rem; color: var(--blue); padding: 0.55rem 0.9rem;
    }
    [data-testid="stExpander"] summary:hover { background: var(--canvas); }

    /* ---------- Form controls: selectbox / multiselect ---------- */
    [data-baseweb="select"] > div {
        background: var(--card) !important; border: 1px solid var(--line-strong) !important;
        border-radius: var(--radius-sm) !important; min-height: 2.5rem; box-shadow: none !important;
    }
    [data-baseweb="select"] > div:hover { border-color: var(--blue) !important; }
    [data-baseweb="select"] div, [data-baseweb="select"] span, [data-baseweb="select"] input {
        color: var(--ink) !important;
    }
    [data-baseweb="select"] svg { fill: var(--muted) !important; }
    /* Multiselect selected-value chips */
    [data-baseweb="tag"] {
        background: #EAF1F5 !important; border: 1px solid #CBE0EA !important; border-radius: 6px !important;
    }
    [data-baseweb="tag"] span { color: var(--navy) !important; }
    [data-baseweb="tag"] svg { fill: var(--blue) !important; }
    /* The dropdown menu popover that lists options */
    [data-baseweb="popover"] [role="listbox"], [data-baseweb="menu"] {
        background: var(--card) !important; border: 1px solid var(--line) !important;
        border-radius: var(--radius-sm) !important; box-shadow: var(--shadow) !important;
    }
    [data-baseweb="popover"] li, [data-baseweb="menu"] li, [role="option"] {
        background: var(--card) !important; color: var(--ink) !important;
    }
    [role="option"]:hover, li[aria-selected="true"] { background: var(--canvas) !important; }

    /* ---------- Text / number inputs ---------- */
    [data-testid="stTextInput"] input, [data-testid="stNumberInput"] input {
        background: var(--card) !important; color: var(--ink) !important;
        border: 1px solid var(--line-strong) !important; border-radius: var(--radius-sm) !important;
    }
    [data-testid="stNumberInput"] button {
        background: var(--canvas) !important; color: var(--navy) !important; border: 1px solid var(--line-strong) !important;
    }

    /* ---------- Slider ---------- */
    [data-testid="stSlider"] [data-baseweb="slider"] > div:nth-child(2) { background: var(--line-strong) !important; }
    [data-testid="stSlider"] [data-baseweb="slider"] > div:nth-child(3) { background: var(--blue) !important; }
    [data-testid="stSlider"] [role="slider"] {
        background: var(--card) !important; border: 2px solid var(--blue) !important; box-shadow: var(--shadow) !important;
    }
    [data-testid="stTickBar"] { display: none; }

    /* ---------- Checkbox ---------- */
    [data-testid="stCheckbox"] span { color: var(--ink) !important; }

    /* ---------- Page banner / kicker ---------- */
    .page-kicker {
        font-size: 0.72rem; font-weight: 700; letter-spacing: 0.08em;
        text-transform: uppercase; margin-bottom: 4px; color: var(--blue);
    }
    .page-banner {
        background: var(--card); border: 1px solid var(--line); border-left: 3px solid var(--blue);
        border-radius: var(--radius-sm); padding: 12px 18px;
        margin-bottom: 14px; box-shadow: var(--shadow);
    }
    .page-banner p { color: var(--ink) !important; font-size: 0.93rem; margin: 0; line-height: 1.5; }

    /* ---------- KPI cards ---------- */
    .kpi-card {
        background: var(--card); border: 1px solid var(--line); border-radius: var(--radius);
        padding: 16px 18px; box-shadow: var(--shadow); height: 100%;
    }
    .kpi-card .kpi-label {
        color: var(--muted); font-size: 0.78rem; font-weight: 600; text-transform: uppercase; letter-spacing: 0.03em;
    }
    .kpi-card .kpi-value { color: var(--navy); font-size: 1.8rem; font-weight: 750; margin-top: 4px; line-height: 1.1; }
    </style>
    """,
    unsafe_allow_html=True,
)

STATUS_PLOTLY_COLORS = {
    "functional": "#2A8C82",
    "functional needs repair": "#D69A36",
    "non functional": "#B94A48",
}
RISK_PLOTLY_COLORS = {"Low": "#2A8C82", "Monitor": "#D8B45A", "High": "#D18A3A", "Critical": "#B94A48"}
PLOTLY_TEMPLATE = "plotly_white"
PLOTLY_BG = dict(paper_bgcolor="#FFFFFF", plot_bgcolor="#FFFFFF")  # keeps every chart's background
                                                                    # identical to the white card it
                                                                    # sits in -- no visible seam.

# Each page gets its own accent color + a short category label ("kicker"),
# so the top of every page looks visually distinct instead of six identical
# gray caption blocks -- and so Methodology visually reads as a different
# TIER of page (reference material) than the four operational pages.
PAGE_META = {
    "Executive Overview": {"kicker": "DAILY OPERATIONS", "accent": "var(--teal)"},
    "Asset Explorer": {"kicker": "DAILY OPERATIONS", "accent": "var(--blue)"},
    "Maintenance Worklist": {"kicker": "DAILY OPERATIONS", "accent": "var(--navy)"},
    "Cost & Capacity Scenario": {"kicker": "PLANNING", "accent": "var(--amber)"},
    "Data & Methodology": {"kicker": "METHODOLOGY & VALIDATION", "accent": "var(--slate)"},
}


def page_banner(page_key, text):
    """What this whole page is for, in one plain sentence -- with a colored
    accent + category label so each page is visually distinct at the top,
    instead of an identical gray caption repeated six times."""
    meta = PAGE_META[page_key]
    st.markdown(
        f'''<div class="page-banner" style="border-left:4px solid {meta["accent"]};">
        <div class="page-kicker" style="color:{meta["accent"]};">{meta["kicker"]}</div>
        <p>{text}</p>
        </div>''',
        unsafe_allow_html=True,
    )


def widget_purpose(purpose, shows, read_as, not_text):
    """Plain-language explanation of a single widget, kept in an expander so
    the default view stays clean."""
    with st.expander("What is this for?"):
        st.markdown(f"**Why it's here:** {purpose}")
        st.markdown(f"**What it shows:** {shows}")
        st.markdown(f"**How to read it:** {read_as}")
        st.caption(f"**Good to know:** {not_text}")


def screen_header(looking_at, pay_attention_to, can_do):
    """Compact decision context for each dashboard page, in plain language."""
    st.markdown(f"**You're looking at:** {looking_at}")
    st.caption(f"**Watch for:** {pay_attention_to}  |  **Do next:** {can_do}")


def chart_note(text):
    """Brief chart interpretation."""
    st.caption(text)


def kpi_card(icon, label, value, accent):
    """A single headline KPI as a colored card -- replaces plain st.metric
    for the Overview's top row so the most-viewed part of the dashboard
    isn't flat white-on-white."""
    st.markdown(
        f'''<div class="kpi-card" style="border-top:3px solid {accent};">
        <div class="kpi-label">{icon} {label}</div>
        <div class="kpi-value">{value}</div>
        </div>''',
        unsafe_allow_html=True,
    )


def empty_state(df, message="No pumps match the selected filters."):
    if len(df) == 0:
        st.info(f"ℹ️ {message}")
        return True
    return False


# ============================================================
# CACHED DATA / MODEL PIPELINE
# ============================================================

@st.cache_data
def load_and_clean_data():
    try:
        train_values = pd.read_csv("training_set_values.csv")
        train_labels = pd.read_csv("training_set_labels.csv")
    except FileNotFoundError as e:
        raise FileNotFoundError(
            "Could not find 'training_set_values.csv' and/or 'training_set_labels.csv' in this "
            "folder. Place both files next to app.py (same folder) and restart the app."
        ) from e
    df = train_values.merge(train_labels, on="id")

    df = df.drop(columns=["recorded_by"])  # confirmed 100% constant -> zero predictive value
    df["construction_year"] = df["construction_year"].replace(0, np.nan)  # 0 = placeholder, not a real year

    geo_meta_cols = [c for c in GEO_LEVELS.values() if c not in FEATURES]
    subset = df[["id"] + FEATURES + geo_meta_cols + [TARGET]].copy()
    for col in CATEGORICAL:
        subset[col] = subset[col].fillna(subset[col].mode()[0])
    for col in geo_meta_cols:
        subset[col] = subset[col].fillna("Unknown")
    subset["construction_year"] = pd.to_numeric(subset["construction_year"], errors="coerce")
    subset["construction_year"] = subset["construction_year"].fillna(subset["construction_year"].median())
    return subset


@st.cache_resource
def train_models(df):
    X = df[FEATURES].copy()
    encoders = {}
    for col in CATEGORICAL:
        le = LabelEncoder()
        X[col] = le.fit_transform(X[col])
        encoders[col] = le

    y_encoder = LabelEncoder()
    y = y_encoder.fit_transform(df[TARGET])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    results = {}

    # sample weights are fit on the TRAIN split only (never on y_test), and
    # used only for the balanced variants below -- the unweighted variants
    # are trained with no weighting at all, so this leaderboard is a genuine
    # same-pipeline comparison of "does balancing help," not an assumption.
    train_sample_weight = compute_sample_weight("balanced", y_train)

    def evaluate(name, model, sample_weight=None):
        model.fit(X_train, y_train, sample_weight=sample_weight)
        preds = model.predict(X_test)
        acc = accuracy_score(y_test, preds)
        report = classification_report(
            y_test, preds, target_names=y_encoder.classes_, output_dict=True
        )
        return {"model": model, "accuracy": acc, "report": report}

    # NOTE: class imbalance is not just a cited problem (Chawla et al. 2002;
    # Saito & Rehmsmeier 2015) -- it is addressed in the model that actually
    # drives every prediction this dashboard shows. Earlier versions of this
    # pipeline applied class_weight="balanced" only to the Decision Tree
    # baseline and left the primary XGBoost model unweighted, which meant
    # the one citation that mattered most for the operationally critical
    # "needs repair" class wasn't actually acted on by the deployed model.
    # Both XGBoost variants are kept below (not just the balanced one) so
    # the precision/recall tradeoff that balancing introduces is visible and
    # measured, not asserted -- see "How good are the predictions, really?"
    # on Data & Methodology for the actual numbers this produces.
    results["XGBoost (unweighted)"] = evaluate(
        "XGBoost (unweighted)",
        XGBClassifier(n_estimators=200, random_state=42, eval_metric="mlogloss"),
    )
    results["XGBoost (balanced)"] = evaluate(
        "XGBoost (balanced)",
        XGBClassifier(n_estimators=200, random_state=42, eval_metric="mlogloss"),
        sample_weight=train_sample_weight,
    )
    results["Decision Tree (unweighted)"] = evaluate(
        "Decision Tree (unweighted)", DecisionTreeClassifier(max_depth=10, random_state=42)
    )
    results["Decision Tree (balanced)"] = evaluate(
        "Decision Tree (balanced)",
        DecisionTreeClassifier(max_depth=10, random_state=42, class_weight="balanced"),
    )

    # --- Leakage-safe scoring for everything the dashboard DISPLAYS ---
    # The primary model is never scored on rows it was trained on. Every
    # predicted_status / needs_repair_confidence value shown anywhere in this
    # dashboard comes from 5-fold stratified cross-validation: each row is
    # scored only by a fold that did NOT train on it. The out-of-fold model
    # is XGBoost (balanced) -- the leaderboard above is what justifies that
    # choice over the unweighted version, not the other way around.
    #
    # This loop is written out manually (instead of calling sklearn's
    # cross_val_predict with fit_params/sample_weight) because passing
    # per-sample weights through cross_val_predict relies on scikit-learn's
    # metadata-routing API, whose exact keyword interface has changed across
    # recent scikit-learn versions. A manual fold loop needs nothing beyond
    # StratifiedKFold.split() and .fit(sample_weight=...), so it behaves
    # identically regardless of which scikit-learn version is installed.
    needs_repair_idx = list(y_encoder.classes_).index("functional needs repair")
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    full_sample_weight = compute_sample_weight("balanced", y)
    oof_proba = np.zeros((len(X), len(y_encoder.classes_)))
    for fold_train_idx, fold_test_idx in skf.split(X, y):
        fold_model = XGBClassifier(n_estimators=200, random_state=42, eval_metric="mlogloss")
        fold_model.fit(
            X.iloc[fold_train_idx], y[fold_train_idx],
            sample_weight=full_sample_weight[fold_train_idx],
        )
        oof_proba[fold_test_idx] = fold_model.predict_proba(X.iloc[fold_test_idx])
    oof_pred_encoded = oof_proba.argmax(axis=1)

    df = df.copy()
    df["predicted_status"] = y_encoder.inverse_transform(oof_pred_encoded)
    df["actual_status"] = df[TARGET]
    df["needs_repair_confidence"] = oof_proba[:, needs_repair_idx]

    return df, results, y_encoder.classes_


def _ahp_score_vector(df, weights):
    """Computes the per-pump AHP priority SCORE (not to be confused with the
    fixed per-criterion WEIGHTS above) -- this is what differs for every
    pump and what the Maintenance Worklist actually ranks by. Only
    population and age are scored; needs_repair_confidence is deliberately
    excluded here (see the AHP comment above) and is shown separately
    instead, as context rather than a ranking input."""
    pop_norm = np.log1p(df["population"]) / np.log1p(df["population"]).max()
    age_norm = 1 - (
        (df["construction_year"] - df["construction_year"].min())
        / (df["construction_year"].max() - df["construction_year"].min())
    )
    return (
        weights["population"] * pop_norm
        + weights["age"] * age_norm
    )


@st.cache_data
def compute_ahp_priority(df):
    df = df.copy()
    df["ahp_priority_score"] = _ahp_score_vector(df, AHP_WEIGHTS)
    return df


@st.cache_data(ttl=86400)
def fetch_live_wpdx(limit=2000):
    """Returns (live_df, fetched_at). fetched_at is captured INSIDE the cached
    call, so it reflects the moment data was actually pulled, not the moment
    the page was viewed -- this is what lets the dashboard show "last pulled
    X ago" accurately even though Streamlit silently reuses the cached result
    on every subsequent page view within the 24h window."""
    params = {
        "$where": "clean_country_name = 'Tanzania'",
        "$order": "report_date DESC",
        "$limit": limit,
    }
    resp = requests.get(WPDX_BASE_URL, params=params, timeout=30)
    resp.raise_for_status()
    live_df = pd.DataFrame(resp.json())
    if "report_date" in live_df.columns:
        live_df["report_date_parsed"] = pd.to_datetime(live_df["report_date"], errors="coerce")
    fetched_at = datetime.now(timezone.utc)
    return live_df, fetched_at


# WPdx's own status wording does not match this project's 3-class training
# taxonomy word-for-word (confirmed against a live pull: WPdx uses labels like
# "needs repair", "Functional", "dry season", "not in use"). Only labels with
# an honest, unambiguous equivalent are mapped below. Anything else is left
# out of the mapping on purpose -- it falls through to "Other / not
# comparable" rather than being guessed into the nearest-sounding class, so
# the historical-vs-current comparison never quietly overstates how much of
# the live feed it actually covers.
WPDX_STATUS_MAP = {
    "functional": "functional",
    "functional but not in use": "functional",
    "non functional": "non functional",
    "not functional": "non functional",
    "abandoned": "non functional",
    "decommissioned": "non functional",
    "needs repair": "functional needs repair",
    "functional needs repair": "functional needs repair",
}


def map_wpdx_status(raw_status):
    """Maps one WPdx status_clean value onto this project's 3-class taxonomy,
    or 'Other / not comparable' if there is no honest equivalent (see
    WPDX_STATUS_MAP above for why some labels -- e.g. 'dry season', 'not in
    use' -- are deliberately left unmapped)."""
    if pd.isna(raw_status):
        return "Other / not comparable"
    return WPDX_STATUS_MAP.get(str(raw_status).strip().lower(), "Other / not comparable")


@st.cache_data
def get_data_vintage():
    """Reads just the date_recorded column from the raw training file, so the
    dashboard can state plainly when this (fixed, historical) dataset was
    actually collected -- answers "is this the newest data?" without anyone
    having to go digging for it."""
    try:
        raw_dates = pd.read_csv("training_set_values.csv", usecols=["date_recorded"])
        parsed = pd.to_datetime(raw_dates["date_recorded"], errors="coerce")
        return parsed.min(), parsed.max()
    except Exception:
        return None, None


def flag_regional_anomalies(df, overall_rate_col="predicted_status", target_value="functional needs repair"):
    region_rates = df.groupby("region")[overall_rate_col].apply(
        lambda s: (s == target_value).mean()
    )
    overall_rate = (df[overall_rate_col] == target_value).mean()
    threshold = overall_rate + 1.5 * region_rates.std()
    flagged = region_rates[region_rates > threshold].sort_values(ascending=False)
    return flagged, overall_rate


# ============================================================
# RUN PIPELINE
# ============================================================

try:
    with st.spinner("Preparing data and training models (first run only)..."):
        cleaned_df = load_and_clean_data()
        results_df, model_results, class_names = train_models(cleaned_df)
        results_df = compute_ahp_priority(results_df)
        results_df["risk_level"] = results_df["needs_repair_confidence"].apply(risk_level)
except FileNotFoundError as e:
    st.error(f"⚠️ {e}")
    st.stop()

# One WPdx status check, reused everywhere it's displayed (sidebar chip +
# the full Data & Methodology section) so we only ever make the live call
# once per cache window, not once per place it's shown.
try:
    wpdx_df, wpdx_fetched_at = fetch_live_wpdx()
    wpdx_ok, wpdx_error = True, None
except Exception as _wpdx_err:
    wpdx_df, wpdx_fetched_at = pd.DataFrame(), None
    wpdx_ok, wpdx_error = False, str(_wpdx_err)

vintage_min, vintage_max = get_data_vintage()

# ============================================================
# LEFT-SIDE NAVIGATION (sidebar = navigation ONLY, no filters here)
# ============================================================

st.sidebar.markdown("### WATER ASSET\n### INTELLIGENCE")
st.sidebar.caption("OPERATIONS PERFORMANCE")
st.sidebar.divider()

PAGES = [
    "Executive Overview",
    "Asset Explorer",
    "Maintenance Worklist",
    "Cost & Capacity Scenario",
    "Data & Methodology",
]
selected_page = st.sidebar.radio("Navigation", PAGES, label_visibility="collapsed")

st.sidebar.divider()
st.sidebar.caption("Decision-support prototype | Tanzania water assets")

if wpdx_ok:
    _age = datetime.now(timezone.utc) - wpdx_fetched_at
    _hours = int(_age.total_seconds() // 3600)
    _age_str = f"{_hours}h ago" if _hours >= 1 else f"{int(_age.total_seconds() // 60)}m ago"
    st.sidebar.caption(f"🌐 WPdx live check: ✅ ok · {_age_str}")
else:
    st.sidebar.caption("🌐 WPdx live check: ⚠️ unavailable right now")

# ============================================================
# HEADER
# ============================================================

st.title("Water Asset Operations Dashboard")
st.caption("Tanzania | Asset condition screening | Maintenance planning and cost scenarios")
st.caption("ANALYTICAL PROTOTYPE  |  Historical-data screening, not a live telemetry or dispatch system.")
with st.expander("Dashboard purpose and decision workflow"):
    st.markdown(
        "This dashboard helps decide **which pumps to send a repair crew to first**, when crews "
        "and budget are limited. It predicts which pumps likely need repair, ranks them by urgency "
        "and impact, shows where they are, and estimates whether fixing them early is cheaper than "
        "a fixed replacement schedule. Every prediction shown here comes from a model tested on "
        "pumps it had never seen, so the numbers reflect how the system would really perform, not "
        "how well it memorized its own training data. These are decision-support signals, not a "
        "guarantee -- a field technician should always confirm the issue on-site before repairing."
    )

# ============================================================
# DATA PROVENANCE -- always visible, on every page, so nobody has to wonder
# "what data am I actually looking at right now."
# ============================================================
with st.container(border=True):
    dcol1, dcol2 = st.columns([1, 2])
    with dcol1:
        st.markdown("**📊 Data powering this dashboard**")
        st.caption(f"{len(results_df):,} pumps")
    with dcol2:
        if vintage_min is not None and pd.notna(vintage_min):
            st.caption(
                f"Field-recorded between **{vintage_min.date()}** and **{vintage_max.date()}** "
                "(Pump It Up / DrivenData dataset)."
            )
        else:
            st.caption("Pump It Up / DrivenData dataset (recording date range unavailable).")
        st.caption(
            "This is a **fixed historical dataset** -- predictions do NOT auto-update with new data. "
            "The live WPdx feed (see Data & Methodology) is for comparison only and does not feed "
            "the model."
        )

# ============================================================
# FILTER SCOPE -- moved from the left sidebar into the page content,
# since the sidebar is now navigation-only.
# ============================================================
with st.container():
    st.markdown("**🔍 Filter Scope**")
    fcol1, fcol2 = st.columns([3, 1])
    with fcol1:
        regions = st.multiselect(
            "Region",
            sorted(results_df["region"].unique()),
        )
    with fcol2:
        st.write("")
        st.write("")
        st.caption(f"{len(regions) if regions else 'All'} region(s) selected")

filtered = results_df.copy()
if regions:
    filtered = filtered[filtered["region"].isin(regions)]

st.divider()

# ============================================================
# PAGE: EXECUTIVE OVERVIEW
# ============================================================
if selected_page == "Executive Overview":
    page_banner(
        "Executive Overview",
        "This is the page to check first. It shows what needs attention right now and where to go "
        "next -- every other page exists to dig deeper into one piece of what you see here.",
    )
    screen_header(
        "A nationwide snapshot of pump condition for the regions you've selected.",
        "Anything marked red or orange, and the Regions to Watch list below.",
        "Check Highest-Priority Assets, then open Maintenance Worklist for the full dispatch order.",
    )

    if empty_state(filtered):
        st.stop()

    flagged_regions, overall_rate = flag_regional_anomalies(filtered)

    st.markdown("#### Portfolio snapshot")
    kcol1, kcol2, kcol3 = st.columns(3)
    with kcol1:
        kpi_card("💧", "Total Pumps", f"{len(filtered):,}", "var(--navy)")
    with kcol2:
        kpi_card("🟠", "Predicted Needs Repair",
                  (filtered["predicted_status"] == "functional needs repair").sum(), "#D18A3A")
    with kcol3:
        kpi_card("🔴", "Predicted Non-Functional",
                  (filtered["predicted_status"] == "non functional").sum(), "#B94A48")
    chart_note(
        "These three counts are measured directly from this dashboard's predictions -- not an "
        "estimate or a projection. (Looking for cost figures? Those live on Cost & Capacity "
        "Scenario, where the assumptions behind them are visible and adjustable.)"
    )
    widget_purpose(
        purpose="give you exactly the 3 numbers worth knowing before anything else -- real counts "
                "only, nothing modeled or hypothetical mixed in.",
        shows="pump counts by predicted status, for the regions you've selected.",
        read_as="a single-glance scope check for the current filter.",
        not_text="a cost or savings figure -- those are deliberately kept on the Cost & Capacity "
                 "Scenario page, where you can see and adjust the assumptions behind them.",
    )

    st.markdown("#### Where to look first")
    # NOTE ON LAYOUT: this is ONE st.columns(2) call, with two widgets
    # stacked inside each column -- not two separate "row" column calls.
    # Putting unrelated widgets in separate st.columns() calls forces each
    # row's height to match its TALLEST widget, which left large dead gaps
    # under short widgets sitting next to tall ones. Stacking within a
    # single column instead lets short widgets sit directly against each
    # other, no forced gap.
    left_col, right_col = st.columns(2)

    with left_col:
        with st.container(border=True):
            st.markdown("**Highest-priority assets**")
            top5 = (
                filtered[filtered["predicted_status"] == "functional needs repair"]
                .sort_values("ahp_priority_score", ascending=False)
                .head(5)
            )
            if not empty_state(top5, "No pumps are currently flagged 'needs repair' in this filter scope."):
                st.dataframe(
                    top5[["id", "region", "risk_level", "population", "ahp_priority_score"]].rename(
                        columns={**PLAIN_LABELS, "risk_level": "Urgency", "ahp_priority_score": "Priority Score"}
                    ),
                    use_container_width=True, hide_index=True,
                )
                chart_note("The 5 most urgent pumps right now. Full ranked list: Maintenance Worklist.")
                widget_purpose(
                    purpose="show you right away that this dashboard gives a usable answer, not just "
                            "charts to look at.",
                    shows="the 5 pumps that most urgently need a repair crew, ranked by a score that "
                          "blends urgency, how many people the pump serves, and how old it is.",
                    read_as="a short preview -- the complete 30-pump ranked list, with a plain-language "
                            "explanation for each one, is on Maintenance Worklist.",
                    not_text="the full list. This is only the top 5, on purpose.",
                )

        with st.container(border=True):
            st.markdown("**Screening urgency levels**")
            risk_counts = filtered["risk_level"].value_counts().reindex(["Low", "Monitor", "High", "Critical"]).fillna(0)
            risk_cols = st.columns([1, 1, 1, 1])
            for col, level in zip(risk_cols, ["Low", "Monitor", "High", "Critical"]):
                col.metric(f"{RISK_EMOJI[level]} {level}", int(risk_counts[level]))
            donut = go.Figure(data=[go.Pie(
                labels=risk_counts.index, values=risk_counts.values, hole=0.55,
                marker=dict(colors=[RISK_PLOTLY_COLORS[l] for l in risk_counts.index]),
                textinfo="percent", hovertemplate="%{label}: %{value} pumps<extra></extra>",
            )])
            donut.update_layout(margin=dict(t=0, b=0, l=0, r=0), height=200, showlegend=True,
                                 legend=dict(orientation="h", y=-0.15), **PLOTLY_BG)
            st.plotly_chart(donut, use_container_width=True)
            chart_note("Share of pumps at each urgency level. 'Critical' + 'High' are worth acting on soon.")
            st.divider()
            st.markdown("**Regions to watch**")
            region_rates_all = (
                filtered.groupby("region")["predicted_status"]
                .apply(lambda s: (s == "functional needs repair").mean())
                .sort_values(ascending=False)
            )
            top_watch = region_rates_all.head(3)
            if len(top_watch) == 0:
                st.caption("Not enough data in this filter to compute a watchlist.")
            for region_name, rate in top_watch.items():
                flagged_here = region_name in flagged_regions.index
                badge = "🔴" if flagged_here else ("🟡" if rate > overall_rate else "🟢")
                extra = " -- noticeably higher than the national average" if flagged_here else ""
                st.markdown(f"{badge} **{region_name}** -- {rate:.0%} of pumps flagged needing repair{extra}")
            widget_purpose(
                purpose="give you one thing worth checking back on regularly -- which regions are "
                        "showing more repair needs than usual.",
                shows="the 3 regions with the highest share of flagged pumps right now, with a flag "
                      "on any that are unusually high compared to the rest of the country.",
                read_as="a short watchlist, not a full ranking. A region showing up here repeatedly "
                        "may be worth an on-site look (water quality, installation practices, terrain).",
                not_text="a confirmed field finding -- it's a statistical pointer worth investigating, "
                         "not proof of a specific cause.",
            )

    with right_col:
        with st.container(border=True):
            st.markdown("**Regional exposure**")
            region_table = filtered.groupby("region").agg(
                Total_Pumps=("id", "count"),
                High_Risk=("risk_level", lambda s: (s.isin(["High", "Critical"])).sum()),
            ).reset_index()
            region_table["Risk Rate"] = region_table["High_Risk"] / region_table["Total_Pumps"]
            region_table_full = region_table.sort_values("High_Risk", ascending=False)

            # Capped to the most-affected regions so this chart's height stays
            # bounded and comparable to the other cards on the page, instead
            # of growing with however many regions Tanzania happens to have.
            TOP_N_REGIONS = 12
            region_table_chart = region_table_full.head(TOP_N_REGIONS).sort_values("High_Risk", ascending=True)

            fig_region = px.bar(
                region_table_chart, x="High_Risk", y="region", orientation="h",
                color="Risk Rate", color_continuous_scale=["#2A8C82", "#D8B45A", "#B94A48"],
                labels={"High_Risk": "High-Urgency Pumps", "region": "Region", "Risk Rate": "Risk Rate"},
                hover_data={"Total_Pumps": True, "Risk Rate": ":.1%"},
                template=PLOTLY_TEMPLATE,
            )
            fig_region.update_layout(height=max(230, 24 * len(region_table_chart)),
                                      margin=dict(l=10, r=10, t=10, b=10), **PLOTLY_BG)
            st.plotly_chart(fig_region, use_container_width=True)
            n_more = len(region_table_full) - len(region_table_chart)
            note = ("Bar length = how many high-urgency pumps; bar color = what share of that "
                    "region's own pumps those are.")
            if n_more > 0:
                note += f" Showing the {TOP_N_REGIONS} most-affected regions -- {n_more} more in the table below."
            chart_note(note)
            widget_purpose(
                purpose="let you see which regions need the most attention without opening the map.",
                shows="how many high-urgency pumps are in each region (bar length), and what share "
                      "of that region's pumps those represent (bar color).",
                read_as="check both -- a short bar can still be dark-colored, meaning a large share "
                        "of THAT region's pumps are high-urgency, even if the total count is small.",
                not_text="a map -- for pump locations, use Asset Explorer.",
            )
            with st.expander("View as table (all regions)"):
                display_region = region_table_full.rename(
                    columns={"Total_Pumps": "Total Pumps", "High_Risk": "High-Urgency Pumps"}
                ).assign(**{"Risk Rate": region_table_full["Risk Rate"].apply(lambda x: f"{x:.1%}")})
                st.dataframe(display_region, use_container_width=True, hide_index=True)

        with st.container(border=True):
            st.markdown("**Current workload**")
            backlog_count = (filtered["predicted_status"] == "functional needs repair").sum()
            st.metric("🧰 Pumps currently flagged for repair", f"{backlog_count:,}")
            top_pump = (
                filtered[filtered["predicted_status"] == "functional needs repair"]
                .sort_values("ahp_priority_score", ascending=False)
                .head(1)
            )
            if len(top_pump):
                tp = top_pump.iloc[0]
                st.caption(
                    f"Most urgent right now: **Pump {tp['id']}** in **{tp['region']}** "
                    f"({RISK_EMOJI[tp['risk_level']]} {tp['risk_level']})."
                )
            st.caption(
                "This is today's real count of the backlog, not a projection. To see what it would "
                "cost to work through it under different crew/budget assumptions, go to **Cost & "
                "Capacity Scenario**. For the full dispatch order, go to **Maintenance Worklist**."
            )
            widget_purpose(
                purpose="give a quick, real number for how big the current repair backlog is, before "
                        "jumping into cost planning.",
                shows="how many pumps are currently flagged as needing repair in your selected regions, "
                      "and which one is the single most urgent.",
                read_as="this is today's actual count, not a forecast.",
                not_text="a cost or savings estimate -- intentionally just a count, with a pointer to "
                         "where the cost scenario lives.",
            )

# ============================================================
# PAGE: ASSET EXPLORER
# ============================================================
elif selected_page == "Asset Explorer":
    page_banner(
        "Asset Explorer",
        "The \"zoom in\" page. Once Executive Overview says something needs attention, this page "
        "shows you exactly where, and lets you check on one specific pump.",
    )
    screen_header(
        "Where the pumps are, and which individual pumps need attention -- narrow down by "
        "status/type below, then look a specific pump up by ID.",
        "Clusters of orange/red markers -- a tight cluster of problem pumps in one area may "
        "point to a shared cause (water quality, installation, terrain) worth investigating.",
        "Narrow the map with the filters below, toggle predicted vs. recorded, or look up one pump by ID.",
    )
    st.subheader("Asset Explorer")

    ecol1, ecol2, ecol3 = st.columns(3)
    with ecol1:
        status_filter = st.multiselect(
            "Predicted status", sorted(filtered["predicted_status"].unique())
        )
    with ecol2:
        wtype_filter = st.multiselect(
            "Waterpoint type", sorted(filtered["waterpoint_type"].unique())
        )
    with ecol3:
        risk_filter = st.multiselect(
            "Urgency level", ["Critical", "High", "Monitor", "Low"]
        )

    explorer_df = filtered.copy()
    if status_filter:
        explorer_df = explorer_df[explorer_df["predicted_status"].isin(status_filter)]
    if wtype_filter:
        explorer_df = explorer_df[explorer_df["waterpoint_type"].isin(wtype_filter)]
    if risk_filter:
        explorer_df = explorer_df[explorer_df["risk_level"].isin(risk_filter)]

    st.divider()
    lookup_id = st.text_input("🔎 Look up a specific pump by ID (optional)")
    if lookup_id.strip():
        match = explorer_df[explorer_df["id"].astype(str) == lookup_id.strip()]
        if len(match):
            r = match.iloc[0]
            st.success(
                f"**Pump {r['id']}** -- {r['region']} | Predicted: **{r['predicted_status']}** "
                f"| Urgency: {RISK_EMOJI[r['risk_level']]} **{r['risk_level']}** | "
                f"Population served: {int(r['population']):,}. For the full priority breakdown, "
                "go to Maintenance Worklist and select this ID."
            )
        else:
            st.info("No pump with that ID in the current filter scope.")

    if empty_state(explorer_df):
        st.stop()
    color_by = st.radio("Color markers by:", ["Predicted Status", "Recorded Status (historical)"], horizontal=True)
    color_col = "predicted_status" if color_by == "Predicted Status" else "actual_status"

    st.markdown("**Legend**")
    legend_cols = st.columns(len(STATUS_COLORS))
    for col, (status, color) in zip(legend_cols, STATUS_COLORS.items()):
        col.markdown(f"{COLOR_EMOJI.get(color, '⚫')} {status}")
    st.caption("Color is always paired with a text label above and in each marker's popup -- never color alone.")

    MAX_MARKERS = 3000
    map_data = explorer_df
    if len(map_data) > MAX_MARKERS:
        st.caption(f"Showing a random sample of {MAX_MARKERS:,} of {len(map_data):,} pumps for performance.")
        map_sample = map_data.sample(MAX_MARKERS, random_state=1)
    else:
        map_sample = map_data

    m = folium.Map(location=[-6.3690, 34.8888], zoom_start=6, tiles="OpenStreetMap")
    cluster = MarkerCluster(name="Pumps").add_to(m)
    for _, row in map_sample.iterrows():
        status_val = row[color_col]
        color = STATUS_COLORS.get(status_val, "gray")
        icon = STATUS_ICONS.get(status_val, "info-sign")
        popup_text = (
            f"<b>ID:</b> {row['id']}<br><b>Region:</b> {row['region']}<br>"
            f"<b>Predicted:</b> {row['predicted_status']}<br><b>Recorded (historical):</b> {row['actual_status']}<br>"
            f"<b>Population served:</b> {int(row['population'])}"
        )
        folium.Marker(
            location=[row["latitude"], row["longitude"]],
            popup=folium.Popup(popup_text, max_width=250),
            icon=folium.Icon(color=color, icon=icon, prefix="glyphicon"),
        ).add_to(cluster)
    # use_container_width lets the map fill the actual content area instead of
    # a hardcoded 1200px -- a fixed width narrower than the page left a white
    # gap on the right, and the mismatch between the fixed render size and the
    # CSS-stretched display size is also what caused the blurriness on zoom/pan.
    st_folium(m, use_container_width=True, height=600, returned_objects=[])
    chart_note("Numbers in circles are cluster counts at this zoom level -- zoom in to see individual "
                "pumps split apart. Click any marker for that pump's ID, region, and population served.")
    widget_purpose(
        purpose="show patterns you can only see on a map -- like a cluster of failing pumps that "
                "might share a single cause.",
        shows="every pump in your current filter, plotted and color-coded by status.",
        read_as="look for clusters of orange or red markers -- a group of problem pumps close "
                "together is worth investigating on-site.",
        not_text="a way to decide which pump in a cluster to visit first -- for that, use "
                 "Maintenance Worklist.",
    )

# ============================================================
# PAGE: MAINTENANCE WORKLIST
# ============================================================
elif selected_page == "Maintenance Worklist":
    page_banner(
        "Maintenance Worklist",
        "The actual output a manager acts on. Everything before this page builds toward one thing: "
        "a single, defensible, ordered list of what to do first.",
    )
    screen_header(
        "Pumps flagged as needing repair, ordered by urgency -- most urgent first.",
        "The top rows -- that's the order a crew should be dispatched in, given limited "
        "budget and capacity.",
        "Pick a pump ID below to see exactly why it's ranked where it is.",
    )
    st.subheader("Ranked maintenance worklist")
    st.caption(
        "Ranking combines urgency, population served, and pump age (weighted roughly "
        "63% / 26% / 11%) into one priority score."
    )
    priority = (
        filtered[filtered["predicted_status"] == "functional needs repair"]
        .sort_values("ahp_priority_score", ascending=False)
        .head(30)
    )
    if not empty_state(priority, "No pumps in this filter scope are currently flagged 'needs repair.'"):
        display_priority = priority[["id", "region", "risk_level", "ahp_priority_score"]].copy()
        display_priority["risk_level"] = display_priority["risk_level"].apply(
            lambda lvl: f"{RISK_EMOJI[lvl]} {lvl}"
        )
        display_priority = display_priority.rename(
            columns={"id": "Pump ID", "region": "Region", "risk_level": "Urgency",
                     "ahp_priority_score": "Priority Score"}
        )
        display_priority["Priority Score"] = display_priority["Priority Score"].round(3)
        st.dataframe(display_priority, use_container_width=True, hide_index=True)
        chart_note("Sorted most-urgent first. Population served, pump age, and the exact score "
                    "breakdown for any pump are one click away in the panel below.")
        widget_purpose(
            purpose="give you one list to work down, instead of making you decide 'which pump "
                    "first' yourself every time. Kept to 4 columns on purpose -- everything else "
                    "about a pump is one click away below, not crammed into this table.",
            shows="the top 30 pumps currently flagged as needing repair, most urgent first.",
            read_as="a dispatch order, not a pure urgency ranking -- a pump serving a lot of people "
                    "can outrank a slightly riskier pump that serves very few.",
            not_text="a risk-only ranking. That's deliberate -- see the panel below for why.",
        )
        st.caption(
            "**How this gets used**: a manager works down this list, dispatches a field technician "
            "to the top entries first, and the technician confirms the issue on-site before repairing."
        )

        st.divider()
        st.subheader("Why is this pump prioritized?")
        selected_id = st.selectbox("Select a pump ID from the list above", priority["id"].tolist())
        row = priority[priority["id"] == selected_id].iloc[0]

        pop_norm = np.log1p(row["population"]) / np.log1p(results_df["population"]).max()
        pop_contrib = AHP_WEIGHTS["population"] * pop_norm
        age_norm = 1 - (
            (row["construction_year"] - results_df["construction_year"].min())
            / (results_df["construction_year"].max() - results_df["construction_year"].min())
        )
        age_contrib = AHP_WEIGHTS["age"] * age_norm
        rank = int(priority.reset_index(drop=True).index[priority["id"] == selected_id][0]) + 1
        # Age at the time of the 2013 survey, NOT current age -- this dataset is a frozen
        # historical snapshot, so "how old was this pump when surveyed" is the only honest
        # age claim we can make without assuming the pump still exists unchanged today.
        age_years_at_survey = int(2013 - row["construction_year"])

        st.markdown(f"**Pump {selected_id} — {RISK_EMOJI[row['risk_level']]} {row['risk_level']} urgency**")

        st.markdown(
            f"> This pump was built around **{int(row['construction_year'])}** (about "
            f"**{age_years_at_survey} years old as of the 2013 survey** -- this dataset doesn't "
            "track age beyond that point) "
            f"and serves an estimated **{int(row['population']):,} people**. The model estimates a "
            f"**{row['needs_repair_confidence']:.0%}** chance it needs repair, which is why it appears "
            f"on this worklist at all. Among flagged pumps, population served and age set its rank: "
            f"it is **#{rank}** on the current priority list."
        )

        colx, coly = st.columns([2, 1])
        with colx:
            st.write("Predicted chance of needing repair")
            st.progress(min(float(row["needs_repair_confidence"]), 1.0))
            st.caption(
                "Shown for context only -- not scored into the priority ranking below. "
                "Weighting a pump's own prediction confidence alongside the filter that uses "
                "that same prediction would double-count one signal (see Data & Methodology)."
            )

            st.write("Population served (scaled)")
            st.progress(min(float(pop_norm), 1.0))
            st.caption(f"Contributes {pop_contrib:.3f} of the priority score (weight: 75%)")

            st.write("Pump age urgency (scaled)")
            st.progress(min(float(age_norm), 1.0))
            st.caption(f"Contributes {age_contrib:.3f} of the priority score (weight: 25%)")
        with coly:
            st.metric("Total Priority Score", f"{row['ahp_priority_score']:.3f}")
            st.metric("Population Served", int(row["population"]))
            st.metric("Year Built", int(row["construction_year"]))
        chart_note("The top bar is shown for context only (it determines whether a pump is on this "
                    "list at all, not where it ranks). The two bars below are what the priority "
                    "score is actually built from -- a pump can rank high even with moderate "
                    "population if it is a comparatively old pump, or vice versa.")
        widget_purpose(
            purpose="answer 'why should I trust this ranking' before anyone has to ask.",
            shows="a plain-language summary, the model's repair-confidence for context, and 2 bars "
                  "showing how much population served and pump age -- the only two weighted "
                  "criteria -- contributed to this pump's priority score.",
            read_as="if a pump ranks high mostly because of population served rather than age, "
                    "that's the system working as intended, not an error.",
            not_text="a probability the pump will fail. These bars show how the score was built, "
                     "not an independent chance of failure.",
        )

        st.caption(
            "Recommended action: schedule a field inspection to confirm the predicted issue before "
            "committing repair resources. Estimates above are model-based, not a guarantee."
        )

# ============================================================
# PAGE: COST & CAPACITY SCENARIO
# ============================================================
elif selected_page == "Cost & Capacity Scenario":
    page_banner(
        "Cost & Capacity Scenario",
        "The page that turns this project from a classifier into a decision tool -- it answers "
        "whether acting on the priority list is worth it financially, under assumptions you can change.",
    )
    screen_header(
        "A side-by-side cost estimate: fixing flagged pumps proactively vs. replacing everything "
        "on a fixed schedule.",
        "Whether 'triage is cheaper' or 'blanket replacement is cheaper' appears below after you "
        "adjust the assumptions to your own numbers.",
        "Change the cost, crew, and horizon inputs to see when the cheaper option flips.",
    )
    st.info(
        "**Why this matters:** catching a failing pump early is only worth it if it's cheaper than "
        "fixing it later, and only if there are enough crews to act on the predictions in time. "
        "The comparison below tests exactly that, using whatever numbers you enter. (Curious how "
        "good the underlying predictions actually are? See Data & Methodology.)"
    )
    st.subheader("Maintenance strategy cost comparison")
    st.caption(
        "Planning assumptions only: the default repair cost is illustrative, not a verified agency "
        "cost. Replacement costs below are grounded in published Tanzania benchmarks (Baumann et "
        "al. 2004/2005; IWMI 2018 Groundwater Africa, Tanzania) rather than a single made-up "
        "number, but are still national literature figures, not locally verified agency costs -- "
        "replace them with locally validated numbers before using this for real budgeting."
    )

    c1, c2, c3 = st.columns(3)
    cost_repair = c1.number_input("Cost per repair (USD)", value=DEFAULT_COST_REPAIR, min_value=1)
    crews = c3.number_input("Number of repair crews available", value=5, min_value=1)

    with c2:
        st.markdown("**Cost per full replacement (USD), by pump type**")
        rc1, rc2, rc3 = st.columns(3)
        cost_replace_handpump = rc1.number_input(
            "Handpump", value=DEFAULT_COST_REPLACE_HANDPUMP, min_value=1,
            help="Full borehole + handpump installation. ~$6,000 per Baumann et al. "
                 "(2004/2005) / IWMI (2018) Tanzania figures.",
        )
        cost_replace_motorized = rc2.number_input(
            "Motorized", value=DEFAULT_COST_REPLACE_MOTORIZED, min_value=1,
            help="Mechanised/motorized extraction (submersible, mono, etc.). ~$12,000 per "
                 "IWMI (2018) Tanzania figure.",
        )
        cost_replace_other = rc3.number_input(
            "Other", value=DEFAULT_COST_REPLACE, min_value=1,
            help="Gravity, wind-powered, and unclassified extraction types -- no "
                 "Tanzania-specific benchmark was found for these, so this stays a "
                 "disclosed placeholder, not a cited figure.",
        )

    c4, c5 = st.columns(2)
    repairs_per_crew_month = c4.number_input("Repairs per crew per month", value=8, min_value=1)
    horizon_months = c5.slider("Planning horizon (months)", 1, 24, 12)

    # Replacement cost is now looked up per-pump by extraction_type tier
    # (handpump / motorized / other), not a single flat figure applied to
    # every pump regardless of what it actually is -- see
    # replacement_cost_series() / EXTRACTION_TYPE_TIER above.
    filtered = filtered.copy()
    filtered["replace_cost"] = replacement_cost_series(
        filtered["extraction_type"], cost_replace_handpump, cost_replace_motorized, cost_replace_other
    )

    flagged = filtered[filtered["predicted_status"] == "functional needs repair"]
    flagged_sorted = flagged.sort_values("ahp_priority_score", ascending=False)
    capacity = crews * repairs_per_crew_month * horizon_months

    reached = flagged_sorted.head(int(capacity))
    unreached = flagged_sorted.iloc[int(capacity):]

    triage_cost = len(reached) * cost_repair
    triage_risk_cost = unreached["replace_cost"].sum()
    triage_total = triage_cost + triage_risk_cost
    blanket_total = filtered["replace_cost"].sum()

    colA, colB = st.columns(2)
    with colA:
        st.markdown("**Predictive Triage Strategy**")
        st.metric("Pumps repaired within capacity", len(reached))
        st.metric("Flagged pumps NOT reached in time", len(unreached))
        st.metric("Estimated total cost", f"${triage_total:,.0f}")
        st.caption(
            f"Includes ${triage_cost:,.0f} to repair the {len(reached):,} pumps reached in time, "
            f"**plus ${triage_risk_cost:,.0f} in assumed full-replacement risk** for the "
            f"{len(unreached):,} flagged pumps NOT reached within capacity -- this total is not "
            "just the repair bill, it's the repair bill plus the cost of what's left exposed."
        )
    with colB:
        st.markdown("**Blanket Replacement Strategy**")
        st.metric("Pumps replaced (all)", len(filtered))
        st.metric("Estimated total cost", f"${blanket_total:,.0f}")
    widget_purpose(
        purpose="surface the exact bottleneck -- 'pumps NOT reached in time' -- that decides which "
                "strategy actually wins.",
        shows="a 2-column comparison: triage's capacity-limited outcome vs. blanket's full-replacement cost.",
        read_as="without the 'not reached' number, the cost comparison alone would hide WHY the "
                "answer can flip between the two strategies.",
        not_text="a recommendation. It's the inputs to one, visible so you can judge the tradeoff "
                 "yourself.",
    )

    fig_cost = go.Figure(data=[
        go.Bar(name="Predictive Triage", x=["Total Cost"], y=[triage_total], marker_color="#247BA0"),
        go.Bar(name="Blanket Replacement", x=["Total Cost"], y=[blanket_total], marker_color="#8A969F"),
    ])
    fig_cost.update_layout(template=PLOTLY_TEMPLATE, height=320, margin=dict(l=10, r=10, t=10, b=10),
                            barmode="group", yaxis_title="Estimated Cost (USD)", **PLOTLY_BG)
    st.plotly_chart(fig_cost, use_container_width=True)
    chart_note("Direct cost comparison under your current inputs above -- whichever bar is shorter "
                "is cheaper under these assumptions. Change crew count or horizon to see it shift.")
    widget_purpose(
        purpose="make the tradeoff visually immediate and testable live, instead of asserted in a "
                "sentence -- this is the capacity-constraint intuition behind this page, made interactive.",
        shows="total estimated cost for each strategy, side by side, under the current inputs above.",
        read_as="change crew capacity on the spot and watch which strategy wins flip.",
        not_text="a forecast of real savings -- a scenario result under stated, adjustable assumptions.",
    )

    if triage_total < blanket_total:
        st.success(
            f"Under these assumptions, predictive triage is cheaper by ${blanket_total - triage_total:,.0f} "
            f"over {horizon_months} months -- but only if crew capacity ({capacity:.0f} repairs) keeps up "
            "with the flagged backlog. If capacity is too low, unreached pumps erode the savings."
        )
    else:
        st.warning(
            "Under these assumptions, blanket replacement comes out cheaper -- when crew capacity is "
            "too constrained relative to the flagged backlog, proactive triage stops paying off and a "
            "fixed replacement cycle wins."
        )

    # --------------------------------------------------------
    # SHORT-TERM vs. LONG-TERM MAINTENANCE HORIZON (what-if only)
    # --------------------------------------------------------
    # Separate from, and does NOT feed into, the triage recommendation
    # above. The comparison above is single-period: repair once now vs.
    # replace once now. It doesn't ask what happens if the SAME pump
    # breaks down again later -- a cheap repair now can still cost more
    # than a replacement would have, once you count it happening more
    # than once over a few years.
    #
    # This dataset is a single snapshot (each pump's status at one
    # inspection), not a repeat-failure history, so there's no observed
    # recurrence rate to learn from -- the "years between repeat repairs"
    # below is a disclosed, user-adjustable assumption, not a fitted
    # number. "Cost of the component" isn't literally modeled either (no
    # parts catalog in this dataset) -- the existing pump-type replacement
    # tiers (handpump/motorized/other) stand in as a proxy for "how big a
    # fix typically is" for that type of pump.
    st.divider()
    st.subheader("What-if: short-term repeated repair vs. long-term replacement")
    st.caption(
        "Exploratory only -- this does not change the repair/replace recommendation above. It asks "
        "a different question: for the pumps flagged nationally as needing repair, is repeatedly "
        "patching them over several years actually cheaper than replacing them once, or does it "
        "just look cheaper because we're only looking at one repair at a time?"
    )

    htcol1, htcol2 = st.columns(2)
    recurrence_years = htcol1.slider(
        "Assumed years between repeat repairs for the same pump", 1, 5, 2,
        help="Disclosed assumption, not derived from this data -- this dataset records a single "
             "inspection snapshot per pump, not a repeat-failure history. Shorten this for pump "
             "types/conditions you'd expect to need more frequent attention.",
    )
    horizon_years = htcol2.slider("Planning horizon (years)", 1, 10, 5)

    n_flagged_national = len(flagged)
    replace_once_total = flagged["replace_cost"].sum()

    years = list(range(0, horizon_years + 1))
    repeated_repair_cumulative = []
    running_total = 0.0
    for y in years:
        if y % recurrence_years == 0:
            running_total += n_flagged_national * cost_repair
        repeated_repair_cumulative.append(running_total)
    replace_once_cumulative = [replace_once_total] * len(years)

    breakeven_year = next(
        (y for y, rc in zip(years, repeated_repair_cumulative) if rc > replace_once_total), None
    )

    fig_horizon = go.Figure()
    fig_horizon.add_trace(go.Scatter(
        x=years, y=repeated_repair_cumulative, mode="lines+markers", name="Repeated repair (short-term)",
        line=dict(color="#247BA0", shape="hv", width=3),
    ))
    fig_horizon.add_trace(go.Scatter(
        x=years, y=replace_once_cumulative, mode="lines", name="Replace once (long-term)",
        line=dict(color="#8A969F", width=3, dash="dash"),
    ))
    if breakeven_year is not None:
        fig_horizon.add_vline(
            x=breakeven_year, line_dash="dot", line_color="#B8862E",
            annotation_text=f"Break-even: year {breakeven_year}", annotation_position="top",
        )
    fig_horizon.update_layout(
        template=PLOTLY_TEMPLATE, height=360,
        margin=dict(l=10, r=10, t=30, b=10),
        xaxis_title="Years from now", yaxis_title="Cumulative cost, all flagged pumps (USD)",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        **PLOTLY_BG,
    )
    st.plotly_chart(fig_horizon, use_container_width=True)

    if breakeven_year is not None:
        chart_note(
            f"Repeating the ${cost_repair:,.0f}/pump repair every {recurrence_years} year(s) across "
            f"all {n_flagged_national:,} currently-flagged pumps overtakes the ${replace_once_total:,.0f} "
            f"one-time replacement cost by year {breakeven_year} of this {horizon_years}-year horizon -- "
            "short-term repair is the cheaper choice only if you don't expect to need this many more "
            "repair cycles than that."
        )
    else:
        chart_note(
            f"Even after {horizon_years} years of repeating repairs every {recurrence_years} year(s), "
            f"repeated repair (${repeated_repair_cumulative[-1]:,.0f}) stays below the one-time "
            f"replacement cost (${replace_once_total:,.0f}) for this cohort -- short-term repair "
            "remains the cheaper path across this whole horizon, under these assumptions."
        )
    widget_purpose(
        purpose="separate 'is it cheap right now' from 'is it cheap over time' -- a repair that "
                "looks cheap in a single-period comparison can still lose to replacement once "
                "it has to happen more than once.",
        shows="two cumulative cost lines for the full set of currently-flagged pumps nationally: "
              "paying for the same repair again every N years, vs. paying once to replace.",
        read_as="where the repeated-repair line crosses above the replace-once line is the point "
                "past which continuing to patch costs more, in total, than replacing would have.",
        not_text="a per-pump or per-component recommendation -- this is a cohort-level, "
                 "assumption-driven exploration, and intentionally does not change the "
                 "repair/replace triage decision shown above.",
    )

    # --------------------------------------------------------
    # REGIONAL / DISTRICT STRATEGY COMPARISON
    # --------------------------------------------------------
    # The comparison above pools the whole filtered dataset into one national
    # capacity and one verdict. That hides unit-level variation: a region or
    # district with very few flagged pumps relative to its total can be
    # cheaper to handle with a scheduled blanket cycle than to staff with a
    # dedicated crew, while a high-density unit clearly favors triage. This
    # section drills the SAME comparison down to whichever region and
    # district(s) you pick, live -- it is not a static table listing every
    # region/district at once, it's the exact same metrics/chart style as
    # the national comparison above, recomputed for exactly what's selected.
    st.divider()
    st.subheader("Regional / district strategy comparison")
    st.caption(
        "Same question as above (\"is triage cheaper than blanket replacement?\"), scoped to a region "
        "-- and, within it, to whichever districts (LGAs) you check. Pick a region, then check or "
        "uncheck individual districts below; the comparison updates immediately for whatever "
        "combination is selected: one district, a handful, or the whole region."
    )

    region_options = sorted(filtered["region"].dropna().unique().tolist())
    if not region_options:
        st.info("ℹ️ No regions in the current filter scope.")
    else:
        # Default to the region with the most flagged pumps, so the first
        # thing shown is the most operationally relevant one, not just
        # whichever region happens to sort first alphabetically.
        region_flag_counts = (
            filtered[filtered["predicted_status"] == "functional needs repair"]
            .groupby("region").size()
        )
        default_region = (
            region_flag_counts.sort_values(ascending=False).index[0]
            if len(region_flag_counts) else region_options[0]
        )
        selected_region = st.selectbox(
            "Region", region_options,
            index=region_options.index(default_region) if default_region in region_options else 0,
        )

        region_df = filtered[filtered["region"] == selected_region]
        district_options = sorted(region_df["lga"].dropna().unique().tolist())

        st.markdown(
            f"**{selected_region}** has **{len(district_options)}** district(s)/LGA(s) in the "
            "current filter scope. Pick which to include below:"
        )
        dcol1, dcol2 = st.columns([3, 1])
        with dcol2:
            select_all = st.checkbox("Select all districts", value=True, key="geo_select_all")
        with dcol1:
            selected_districts = st.multiselect(
                "Districts (LGAs) to include",
                district_options,
                default=district_options if select_all else [],
                help="Check/uncheck any combination -- one district, several, or all of them. "
                     "The comparison below recomputes for exactly this selection.",
            )

        geo_crews_col1, geo_crews_col2 = st.columns(2)
        geo_crews = geo_crews_col1.number_input(
            "Repair crews PER district in this selection", value=1, min_value=1,
            help="This is crews per district, not one pool shared across every district you "
                 "check. Tanzania's rural water sector is run by RUWASA with one district "
                 "manager/team per district (LGA), not one team covering a whole region -- "
                 "pooling capacity across districts the way an earlier version of this page did "
                 "would let a crowded district silently 'borrow' capacity from a quiet "
                 "neighboring district, which isn't how dispatch actually works.",
        )
        geo_repairs_per_crew = geo_crews_col2.number_input(
            "Repairs per crew per month (this selection)",
            value=repairs_per_crew_month, min_value=1,
        )
        geo_capacity_per_district = geo_crews * geo_repairs_per_crew * horizon_months

        if not selected_districts:
            st.info("ℹ️ Select at least one district above to see the comparison.")
        else:
            geo_group = region_df[region_df["lga"].isin(selected_districts)]

            # Capacity is allocated PER DISTRICT, not pooled across the whole
            # selection: each district's own flagged pumps are ranked and
            # triaged against that district's own capacity, then the results
            # are summed. This matters because the earlier pooled version
            # could silently let one crowded district's pumps consume all the
            # modeled capacity while a quieter neighboring district's own
            # crew sat unused on paper -- the opposite of how dispatch works
            # when each district runs its own team.
            district_rows = []
            g_reached_frames, g_unreached_frames = [], []
            for d_name in selected_districts:
                d_group = geo_group[geo_group["lga"] == d_name]
                d_flagged = d_group[d_group["predicted_status"] == "functional needs repair"].sort_values(
                    "ahp_priority_score", ascending=False
                )
                d_reached = d_flagged.head(int(geo_capacity_per_district))
                d_unreached = d_flagged.iloc[int(geo_capacity_per_district):]
                g_reached_frames.append(d_reached)
                g_unreached_frames.append(d_unreached)
                district_rows.append({
                    "District (LGA)": d_name,
                    "Total pumps": len(d_group),
                    "Flagged (needs repair)": len(d_flagged),
                    "Capacity (this district's crew)": int(geo_capacity_per_district),
                    "Reached in time": len(d_reached),
                    "Not reached": len(d_unreached),
                    "Triage cost (USD)": len(d_reached) * cost_repair + d_unreached["replace_cost"].sum(),
                    "Blanket cost (USD)": d_group["replace_cost"].sum(),
                })
            g_reached = pd.concat(g_reached_frames) if g_reached_frames else geo_group.iloc[0:0]
            g_unreached = pd.concat(g_unreached_frames) if g_unreached_frames else geo_group.iloc[0:0]
            g_flagged = geo_group[geo_group["predicted_status"] == "functional needs repair"]
            district_breakdown_df = pd.DataFrame(district_rows)

            g_triage_cost = len(g_reached) * cost_repair
            g_triage_risk_cost = g_unreached["replace_cost"].sum()
            g_triage_total = g_triage_cost + g_triage_risk_cost
            g_blanket_total = geo_group["replace_cost"].sum()

            scope_label = (
                f"{selected_region} (all {len(district_options)} districts)"
                if len(selected_districts) == len(district_options)
                else f"{selected_region} -- {len(selected_districts)} of {len(district_options)} "
                     "districts selected"
            )
            st.markdown(f"**Showing: {scope_label}**")

            gcolA, gcolB = st.columns(2)
            with gcolA:
                st.markdown("**Predictive Triage Strategy**")
                st.metric("Pumps repaired within capacity", len(g_reached))
                st.metric("Flagged pumps NOT reached in time", len(g_unreached))
                st.metric("Estimated total cost", f"${g_triage_total:,.0f}")
                st.caption(
                    f"Includes ${g_triage_cost:,.0f} to repair the {len(g_reached):,} pumps reached "
                    f"in time, plus ${g_triage_risk_cost:,.0f} in assumed full-replacement risk for "
                    f"the {len(g_unreached):,} flagged pumps not reached within this selection's "
                    "capacity."
                )
            with gcolB:
                st.markdown("**Blanket Replacement Strategy**")
                st.metric("Pumps replaced (all, in selection)", len(geo_group))
                st.metric("Estimated total cost", f"${g_blanket_total:,.0f}")

            fig_geo = go.Figure(data=[
                go.Bar(name="Predictive Triage", x=["Total Cost"], y=[g_triage_total], marker_color="#247BA0"),
                go.Bar(name="Blanket Replacement", x=["Total Cost"], y=[g_blanket_total], marker_color="#8A969F"),
            ])
            fig_geo.update_layout(template=PLOTLY_TEMPLATE, height=300, margin=dict(l=10, r=10, t=10, b=10),
                                   barmode="group", yaxis_title="Estimated Cost (USD)", **PLOTLY_BG)
            st.plotly_chart(fig_geo, use_container_width=True)
            chart_note("Direct cost comparison for exactly the region/district selection above -- "
                        "change the checkboxes and this redraws immediately.")

            if g_triage_total < g_blanket_total:
                st.success(
                    f"For **{scope_label}**, predictive triage is cheaper by "
                    f"${g_blanket_total - g_triage_total:,.0f} over {horizon_months} months, given "
                    f"{geo_crews} crew(s) **per district** at {geo_repairs_per_crew} repairs/month "
                    f"each ({len(selected_districts)} district(s) in this selection)."
                )
            else:
                st.warning(
                    f"For **{scope_label}**, blanket replacement comes out cheaper under this "
                    "selection's per-district crew capacity -- too few flagged pumps relative to "
                    "the total, or too little crew capacity to make dedicated triage worth it here."
                )
            widget_purpose(
                purpose="test whether the national triage-vs-blanket verdict holds at the level "
                        "decisions actually get made at -- a specific region, or specific districts "
                        "within it -- instead of leaving that only as a national aggregate.",
                shows="the identical triage-vs-blanket cost comparison as the national section "
                      "above, scoped live to whichever region and district(s) you select.",
                read_as="a selection with a dense cluster of flagged pumps is where triage is most "
                        "likely to win; a sparse one is where blanket replacement more often wins -- "
                        "select different districts to watch this verdict change in real time.",
                not_text="a staffing plan on its own -- it uses the crew assumptions entered above, "
                         "which should be replaced with this area's real, locally known capacity "
                         "before this is used for actual budgeting.",
            )

            with st.expander("Per-district breakdown within this selection"):
                st.dataframe(
                    district_breakdown_df.sort_values("Flagged (needs repair)", ascending=False),
                    use_container_width=True, hide_index=True,
                )
                st.caption(
                    "Each district's own capacity, reached/not-reached count, and cost -- computed "
                    "with its own crew, not a pool shared across the other districts in this "
                    "selection. The totals shown above (and the chart) are the sum of these rows, "
                    "not a single combined ranking across districts."
                )

                not_in_selection = [d for d in district_options if d not in selected_districts]
                if not_in_selection:
                    excluded_rows = []
                    for d_name in not_in_selection:
                        d_group = region_df[region_df["lga"] == d_name]
                        d_flagged = d_group[d_group["predicted_status"] == "functional needs repair"]
                        excluded_rows.append({
                            "District (LGA)": d_name,
                            "Total pumps": len(d_group),
                            "Flagged (needs repair)": len(d_flagged),
                        })
                    st.caption("Not currently selected, for reference:")
                    st.dataframe(pd.DataFrame(excluded_rows), use_container_width=True, hide_index=True)

            # --------------------------------------------------------
            # TRAVEL & LOGISTICS (one route PER DISTRICT, color-coded)
            # --------------------------------------------------------
            # The cost comparison above treats every flagged pump as equally
            # cheap to reach -- it only counts parts/labor, never the crew's
            # drive time between pumps. That's unrealistic once pumps are
            # spread across a district rather than clustered in one town.
            #
            # This section used to merge every selected district's flagged
            # pumps into ONE combined route, as if a single crew drove
            # between districts -- which contradicted the per-district crew
            # capacity fix above (each district has its OWN crew). Routing
            # is now done the same way: one route per selected district,
            # each its own color on the map (so a region with, say, 7
            # districts selected shows 7 distinctly colored routes/clusters,
            # matching 7 separate crews), with per-district and combined
            # metrics shown separately -- not pooled into a single number
            # that implies one crew is doing all of it.
            st.divider()
            st.subheader("Travel & logistics for this selection")
            st.caption(
                f"One route per district in **{scope_label}** -- each district's own crew visits "
                "only its own flagged pumps (nearest-neighbor route, the standard fast heuristic "
                "for this kind of routing problem), starting from that district's northernmost "
                "flagged pump. Districts are color-coded below so you can see which cluster "
                "belongs to which crew."
            )

            tcol1, tcol2, tcol3 = st.columns(3)
            travel_speed_kmh = tcol1.slider(
                "Average crew travel speed (km/h)", 5, 60, DEFAULT_TRAVEL_SPEED_KMH,
                help="Rural/unpaved roads are slower than the national average driving speed -- "
                     "adjust this to match local road conditions for the selection above.",
            )
            cost_per_km = tcol2.number_input(
                "Vehicle + fuel cost per km (USD)", value=DEFAULT_COST_PER_KM, min_value=0.0,
                step=0.05, format="%.2f",
                help="Illustrative default -- replace with the agency's real per-km vehicle "
                     "operating cost before using this for budgeting.",
            )
            circuity_factor = tcol3.number_input(
                "Road circuity factor", value=DEFAULT_ROAD_CIRCUITY_FACTOR, min_value=1.0,
                step=0.05, format="%.2f",
                help="Multiplies straight-line distance up toward a real road distance. "
                     "Published rural African road-circuity studies typically put this "
                     "factor at 1.2-1.5x. Still a proxy -- no routed road network was used -- "
                     "but a disclosed, literature-grounded correction rather than uncorrected "
                     "straight-line distance.",
            )

            # One qualitative color per district, cycled if there are more
            # districts selected than colors in the palette.
            district_colors = {
                d_name: SEGMENT_COLOR_PALETTE[i % len(SEGMENT_COLOR_PALETTE)]
                for i, d_name in enumerate(selected_districts)
            }

            district_routes = {}   # d_name -> (route_df, straight_line_km, total_km)
            travel_rows_disp = []
            n_missing_coords_total = 0
            for d_name in selected_districts:
                d_group = geo_group[geo_group["lga"] == d_name]
                d_flagged_all = d_group[d_group["predicted_status"] == "functional needs repair"]
                d_coords_valid = d_flagged_all[d_flagged_all["longitude"] >= MIN_VALID_LONGITUDE]
                n_missing_coords_total += len(d_flagged_all) - len(d_coords_valid)
                if len(d_coords_valid) < 2:
                    travel_rows_disp.append({
                        "District (LGA)": d_name,
                        "Flagged pumps (geocoded)": len(d_coords_valid),
                        "Route distance, circuity-adj. (km)": None,
                        "Est. travel time (hrs)": None,
                        "Est. travel cost (USD)": None,
                    })
                    continue
                r_df, legs = nearest_neighbor_route(
                    d_coords_valid[["id", "latitude", "longitude", "lga"]]
                )
                r_df = r_df.reset_index(drop=True)
                r_df["stop_order"] = r_df.index + 1
                straight_km = sum(legs)
                total_km = straight_km * circuity_factor
                district_routes[d_name] = (r_df, straight_km, total_km)
                travel_rows_disp.append({
                    "District (LGA)": d_name,
                    "Flagged pumps (geocoded)": len(r_df),
                    "Route distance, circuity-adj. (km)": round(total_km, 1),
                    "Est. travel time (hrs)": round(total_km / travel_speed_kmh, 1),
                    "Est. travel cost (USD)": round(total_km * cost_per_km, 2),
                })

            if n_missing_coords_total:
                st.caption(
                    f"ℹ️ {n_missing_coords_total:,} flagged pump(s) across this selection carry "
                    "placeholder (0, 0) coordinates in the source data and are excluded from the "
                    "routes below."
                )

            if not district_routes:
                st.info(
                    "ℹ️ No district in this selection has at least 2 geocoded flagged pumps -- not "
                    "enough to build a route. Pick a region/district with more flagged pumps, or "
                    "widen the selection above."
                )
            else:
                total_distance_km = sum(t[2] for t in district_routes.values())
                travel_cost = sum(t[2] * cost_per_km for t in district_routes.values())
                per_district_hours = [t[2] / travel_speed_kmh for t in district_routes.values()]
                max_travel_time_hours = max(per_district_hours)

                rcol1, rcol2, rcol3 = st.columns(3)
                rcol1.metric("Total distance, all crews combined", f"{total_distance_km:,.0f} km")
                rcol2.metric("Longest single crew's travel time", f"{max_travel_time_hours:,.1f} hrs")
                rcol3.metric("Total travel cost, all crews combined", f"${travel_cost:,.0f}")
                st.caption(
                    f"{len(district_routes)} of {len(selected_districts)} selected district(s) "
                    "routed. Distance and cost are summed across districts (each crew burns its "
                    "own fuel, so dollars add up) -- travel **time** is NOT summed, since each "
                    "district's crew operates in parallel on its own route; the figure above is "
                    "the slowest single crew, i.e. how long the whole operation takes to finish."
                )

                with st.expander("Per-district route breakdown"):
                    st.dataframe(pd.DataFrame(travel_rows_disp), use_container_width=True, hide_index=True)
                    st.caption(
                        "Districts with fewer than 2 geocoded flagged pumps show blank route "
                        "figures -- not enough stops to route."
                    )

                map_view = st.segmented_control(
                    "Map view", options=["Pumps only", "Route"], default="Route",
                    key="travel_map_view",
                    help="Same map, same pumps -- switch between just seeing where they are and "
                         "seeing each district's computed visiting order.",
                )
                if map_view is None:
                    map_view = "Route"

                fig_route = go.Figure()
                all_lats, all_lons = [], []
                for d_name, (r_df, straight_km, total_km) in district_routes.items():
                    color = district_colors[d_name]
                    all_lats.extend(r_df["latitude"].tolist())
                    all_lons.extend(r_df["longitude"].tolist())
                    if map_view == "Route":
                        fig_route.add_scattermapbox(
                            lat=r_df["latitude"], lon=r_df["longitude"],
                            mode="lines", line=dict(color=color, width=2),
                            hoverinfo="skip", showlegend=False,
                        )
                        fig_route.add_scattermapbox(
                            lat=r_df["latitude"], lon=r_df["longitude"],
                            mode="markers+text", text=r_df["stop_order"].astype(str),
                            textposition="top right",
                            marker=dict(size=11, color=color),
                            hovertext=r_df["lga"], name=d_name,
                        )
                    else:
                        fig_route.add_scattermapbox(
                            lat=r_df["latitude"], lon=r_df["longitude"],
                            mode="markers",
                            marker=dict(size=11, color=color),
                            hovertext=r_df["lga"], name=d_name,
                        )
                fig_route.update_layout(
                    mapbox_style="open-street-map", margin=dict(l=0, r=0, t=10, b=0),
                    height=460,
                    mapbox=dict(zoom=7, center=dict(
                        lat=sum(all_lats) / len(all_lats), lon=sum(all_lons) / len(all_lons)
                    )),
                    showlegend=True,
                    legend=dict(title="District (crew)"),
                )
                st.plotly_chart(fig_route, use_container_width=True)
                if map_view == "Route":
                    chart_note(
                        "Each color is a different district's crew and route -- numbered markers "
                        "are that crew's visit order, not pump IDs. Lines are circuity-adjusted "
                        f"({circuity_factor:.2f}x) straight-line paths, still a proxy, not a routed "
                        "road path."
                    )
                else:
                    chart_note(
                        "Same flagged pumps as the route view, colored the same way by district, "
                        "shown without visiting order -- switch to 'Route' above to see it."
                    )
                widget_purpose(
                    purpose="make the 'how spread out are these pumps, really, and whose crew "
                            "covers what' question visible and costed, instead of implicitly "
                            "assumed away by the per-pump repair cost above or flattened into one "
                            "combined route that no single crew would actually drive.",
                    shows="each selected district's own flagged pumps, color-coded by district, "
                          "toggled between a plain location view and each district's own "
                          "visiting order with the resulting distance, time, and cost.",
                    read_as="a tight, single-color cluster means low travel overhead for that "
                            "district's crew; widely spread markers of one color mean that "
                            "district's route is doing real work the flat per-repair cost doesn't "
                            "capture.",
                    not_text="a real driving route -- no routed road network was used, so this is "
                             "a circuity-corrected straight-line proxy, disclosed as such rather "
                             "than presented as GPS turn-by-turn directions. Also not one crew "
                             "driving between districts -- each color is its own crew, confined "
                             "to its own district.",
                )

                logistics_adjusted_total = g_triage_total + travel_cost
                fig_logistics = go.Figure(data=[
                    go.Bar(name="Repair + replacement risk", x=["Predictive Triage"],
                           y=[g_triage_total], marker_color="#247BA0"),
                    go.Bar(name="Travel logistics (all crews)", x=["Predictive Triage"],
                           y=[travel_cost], marker_color="#B8862E"),
                    go.Bar(name="Blanket Replacement", x=["Blanket Replacement"],
                           y=[g_blanket_total], marker_color="#8A969F"),
                ])
                fig_logistics.update_layout(
                    template=PLOTLY_TEMPLATE, height=320, barmode="stack",
                    margin=dict(l=10, r=10, t=10, b=10), yaxis_title="Estimated Cost (USD)", **PLOTLY_BG
                )
                st.plotly_chart(fig_logistics, use_container_width=True)
                chart_note(
                    "Predictive Triage's bar is now stacked: repair + replacement-risk cost (as "
                    "computed above) plus the summed travel cost of every district's own crew in "
                    "this selection, so the comparison against Blanket Replacement includes the "
                    "logistics this section adds. Blanket Replacement's own travel cost isn't "
                    "modeled here -- it follows a different, fixed-rotation operating pattern, out "
                    "of scope for this route-based estimate."
                )

                if logistics_adjusted_total < g_blanket_total:
                    st.success(
                        f"For **{scope_label}**, predictive triage is still cheaper by "
                        f"${g_blanket_total - logistics_adjusted_total:,.0f} even after adding "
                        f"${travel_cost:,.0f} in combined travel logistics across all routed "
                        "districts' crews."
                    )
                else:
                    st.warning(
                        f"For **{scope_label}**, adding ${travel_cost:,.0f} in combined travel "
                        f"logistics flips the verdict: blanket replacement (${g_blanket_total:,.0f}) "
                        f"now comes out cheaper than predictive triage with travel included "
                        f"(${logistics_adjusted_total:,.0f})."
                    )

# ============================================================
# PAGE: DATA & METHODOLOGY
# ============================================================
elif selected_page == "Data & Methodology":
    page_banner(
        "Data & Methodology",
        "The reference page. Nothing claimed elsewhere in this dashboard gets to hide behind a "
        "confident sentence -- everything is checkable here. This page is for anyone validating "
        "the system, not for day-to-day operations.",
    )
    st.subheader("What's reproduced from the paper vs. original to this project")
    st.markdown(
        """
**Reproduced from Pathak & Shalini (2023):**
- The prediction task (3-class pump status classification) and the Pump It Up dataset
- The motivating problem: severe class imbalance (the paper proposed TabNet + Focal Loss to address it)
- We studied and validated the paper's Focal Loss formulation independently before deciding how to
  extend it; the dashboard's primary classifier is XGBoost for proven deployment reliability under
  this project's timeline, with the Focal-Loss motivation carried through as an actual
  class-balanced training objective (see item 10 below) rather than reproducing TabNet's
  architecture verbatim.

**Original to this project (not in the paper):**
1. Per-class precision/recall/F1 for every model (the paper reports only overall accuracy)
2. A second baseline model family (Decision Tree, unweighted and class-balanced) to test whether
   model complexity earns anything
3. A weighted, consistency-checked priority ranking (urgency + population served + pump age)
4. A cost-policy comparison between predictive triage and blanket replacement, with adjustable assumptions
5. A live current-data check (WPdx API) addressing the aging-dataset critique
6. A one-time historical validation check against ground truth (see below)
7. An automatic regional risk-spike flag ("Regions to watch" on Executive Overview)
8. An explicit decision chain: dashboard viewer → prioritized list → field technician dispatch →
   on-site repair/defer decision
9. Leakage-safe scoring: every predicted_status and needs_repair_confidence value shown anywhere
   in this dashboard comes from 5-fold cross-validation, not from a model scored on the rows it was
   trained on. The accuracy/precision/recall numbers below come from a separate, further
   train/test split, independent of the displayed predictions.
10. Class-balanced training for the primary model itself: XGBoost is trained with balanced sample
    weights (not just cited as a problem -- see "How good are the predictions, really?" below for
    the measured recall/precision tradeoff this produces, benchmarked against the same model
    trained unweighted).
11. A regional/district strategy comparison (Cost & Capacity Scenario) extending the national
    triage-vs-blanket cost comparison down to each region or district (LGA), since a policy that
    wins nationally in aggregate can lose for a specific administrative unit with a different
    flagged-pump density.

**Known limitations, stated plainly:**
- Cost figures on the Cost & Capacity Scenario page are illustrative/literature-sourced, not this
  agency's real costs
- WPdx (the live feed below) lacks a population column, so the priority score still uses Pump It
  Up's population field -- the live feed is for comparison only, not (yet) for retraining
- The model predicts from a single snapshot per pump, not a time series -- there is no "how long
  has this pump been flagged" signal yet
- Only 8 of the dataset's ~40 columns are used as model features (extraction type, quantity,
  waterpoint type, population, region, coordinates, construction year). Columns with heavy
  missingness (funder, installer, scheme_management, public_meeting, permit) and several other
  available fields (payment, water_quality, management, source) were left out rather than imputed
  or encoded -- a deliberate scoping choice for this project's timeline, not a data limitation, and
  one of the more likely reasons this dashboard's accuracy sits a few points below the ~82-83%
  ceiling reported by richer-feature-set solutions on the same competition leaderboard
- The regional anomaly flag ("Regions to watch") and the regional/district strategy comparison
  below are both CROSS-SECTIONAL (comparing regions/districts against each other at a single point
  in time) -- not the TEMPORAL control-chart/EARS-style monitoring (comparing a region against its
  own history over time) that the literature behind the mean+k·SD rule actually describes. This
  dataset is a one-time snapshot, so the temporal version isn't possible here; the cross-sectional
  version answers a related but different question ("which regions/districts look worse than the
  rest of the country right now," not "has this region gotten worse than it used to be")
        """
    )

    st.divider()
    st.subheader("Priority ranking methodology (AHP)")
    st.caption(
        "Two different numbers get used in this dashboard and it's easy to mix them up: a "
        "**weight** is fixed and describes one criterion's general importance (there are only 2, "
        "shown below). A **score** is computed per pump and changes for every row -- it's what "
        "actually ranks the Maintenance Worklist. This section shows exactly how the weights were "
        "derived, and is transparent about where subjectivity enters the process."
    )
    st.info(
        "**Why only 2 criteria, not 3?** An earlier version of this dashboard also weighted the "
        "model's own repair-confidence score as a third AHP criterion. That was removed: a pump "
        "only reaches this list *because* the model predicted \"needs repair,\" so weighting that "
        "same model's confidence in that same prediction as a separate, independent criterion "
        "double-counts one underlying signal rather than combining two independent pieces of "
        "evidence. Confidence is still shown on the Maintenance Worklist for context -- it's just "
        "no longer scored into the ranking below."
    )

    st.markdown("**Step 1 -- the pairwise comparison judgment (Saaty 1-9 scale)**")
    st.caption(
        "This matrix IS the subjective judgment call: Population is judged moderately more "
        "important than Age (Saaty value 3) -- the same judgment that was already part of the "
        "original 3-criterion matrix, carried over unchanged. AHP does not remove this "
        "subjectivity -- it only makes it explicit and checks it for internal consistency."
    )
    pairwise_display = pd.DataFrame(
        AHP_PAIRWISE_MATRIX, index=["Population", "Age"],
        columns=["Population", "Age"],
    ).round(3)
    st.dataframe(pairwise_display, use_container_width=True)

    st.markdown("**Step 2 -- derived weights and consistency check**")
    wcol1, wcol2, wcol3 = st.columns(3)
    wcol1.metric("Weight: Population", f"{AHP_WEIGHTS['population']:.4f}")
    wcol2.metric("Weight: Age", f"{AHP_WEIGHTS['age']:.4f}")
    wcol3.metric("Consistency Ratio", f"{AHP_CONSISTENCY_RATIO:.4f}",
                 help="CR < 0.10 means the pairwise judgment above doesn't logically contradict "
                      "itself. It does NOT mean the weights are objectively correct.")
    st.caption(
        f"CR = {AHP_CONSISTENCY_RATIO:.4f}. With only 2 criteria, a reciprocal pairwise matrix is "
        "always perfectly consistent by construction (CR = 0) -- there is no way for a single "
        "judgment to contradict itself. That removes one source of methodological uncertainty, "
        "but **it does not make the underlying judgment itself less subjective** -- a different, "
        "equally defensible judgment (e.g. weighting Age highest instead of Population) is just as "
        "mathematically valid. That's exactly why the sensitivity analysis below exists."
    )

    st.divider()
    st.markdown("**Step 3 -- sensitivity analysis: how much does the ranking depend on these weights?**")
    st.caption(
        "Since the weights above encode one subjective judgment, not an objective truth, this "
        "checks whether the Maintenance Worklist's top-priority pumps are robust to that choice, "
        "or whether a different reasonable judgment would send crews somewhere completely "
        "different. We compare the current weighting against two alternative, equally defensible "
        "scenarios."
    )
    sensitivity_scenarios = {
        "Current (Population-dominant)": AHP_WEIGHTS,
        "Equal weights (no criterion favored)": {"population": 1 / 2, "age": 1 / 2},
        "Age-first (Age-dominant)": {
            "population": AHP_WEIGHTS["age"],
            "age": AHP_WEIGHTS["population"],
        },
    }
    needs_repair_pool = filtered[filtered["predicted_status"] == "functional needs repair"].copy()
    scenario_top_ids = {}
    for scenario_name, scenario_weights in sensitivity_scenarios.items():
        scored = needs_repair_pool.copy()
        scored["_sens_score"] = _ahp_score_vector(scored, scenario_weights)
        scenario_top_ids[scenario_name] = set(
            scored.sort_values("_sens_score", ascending=False).head(30)["id"]
        )

    baseline_name = "Current (Population-dominant)"
    baseline_ids = scenario_top_ids[baseline_name]
    sens_rows = []
    for scenario_name, ids in scenario_top_ids.items():
        overlap = len(ids & baseline_ids)
        sens_rows.append({
            "Weighting scenario": scenario_name,
            "Overlap with current top-30": f"{overlap}/30 ({overlap / 30:.0%})",
        })
    st.dataframe(pd.DataFrame(sens_rows), use_container_width=True, hide_index=True)

    equal_overlap = len(scenario_top_ids["Equal weights (no criterion favored)"] & baseline_ids)
    agefirst_overlap = len(scenario_top_ids["Age-first (Age-dominant)"] & baseline_ids)
    min_overlap_pct = min(equal_overlap, agefirst_overlap) / 30
    if min_overlap_pct >= 0.7:
        st.success(
            f"The top-30 priority list is **robust**: at least {min_overlap_pct:.0%} of the same "
            "pumps stay in the top-30 even under meaningfully different weighting philosophies. "
            "The specific judgment encoded in Step 1 matters less than it might seem -- these pumps "
            "would likely be flagged as high-priority under several reasonable perspectives."
        )
    else:
        st.warning(
            f"The top-30 priority list is **sensitive to the weighting choice**: only "
            f"{min_overlap_pct:.0%} overlap under an alternative scenario. This means which pumps "
            "get visited first depends meaningfully on whose judgment set the weights -- a real "
            "limitation worth stating plainly rather than hiding behind a single confident ranking."
        )
    widget_purpose(
        purpose="directly answer the critique that AHP weights encode one person's subjective "
                "judgment -- by testing whether the resulting priority list actually depends on "
                "that judgment, instead of just asserting the weights are fine.",
        shows="the current weighted ranking's top-30 pumps compared against two alternative, "
              "equally defensible weighting philosophies.",
        read_as="high overlap = the recommendation is robust despite the subjectivity in the "
                "weights; low overlap = the ranking is fragile and the weighting choice itself "
                "needs to be defended, not just assumed.",
        not_text="a claim that the current weights are correct -- it's a check on how much that "
                 "would matter if they weren't.",
    )

    st.divider()
    st.subheader("How good are the predictions, really?")
    st.caption(
        "This section exists for anyone deciding whether to trust this system -- not for day-to-day "
        "use. The short version: no model catches every failing pump without also raising some false "
        "alarms, and the right balance depends on what's more costly for your agency -- a missed "
        "repair, or a wasted crew trip."
    )

    comparison_rows = []
    for name, res in model_results.items():
        row = res["report"]["functional needs repair"]
        for metric in ["precision", "recall", "f1-score"]:
            comparison_rows.append({"Model": name, "Metric": metric, "Value": row[metric]})
    comparison_df = pd.DataFrame(comparison_rows)

    st.markdown("**Catching real repairs vs. avoiding false alarms, across all four models**")
    fig_compare_models = px.bar(
        comparison_df, x="Metric", y="Value", color="Model", barmode="group",
        color_discrete_sequence=["#247BA0", "#17324D", "#2A9D8F", "#E58A2B"],
        template=PLOTLY_TEMPLATE, range_y=[0, 1],
    )
    fig_compare_models.update_layout(height=380, margin=dict(l=10, r=10, t=10, b=10), **PLOTLY_BG)
    st.plotly_chart(fig_compare_models, use_container_width=True)
    chart_note("'Precision' = of the pumps a model flagged, how many really needed repair (higher = "
                "fewer wasted crew trips). 'Recall' = of the pumps that really needed repair, how many "
                "the model caught (higher = fewer missed repairs). 'F1' balances the two.")
    widget_purpose(
        purpose="expose the one tradeoff that actually matters -- overall accuracy would bury it "
                "under the easy majority ('working fine') class.",
        shows="precision/recall/F1 for the 'needs repair' class only, across all 4 models, measured "
              "on pumps held out of training.",
        read_as="higher recall = fewer missed repairs; higher precision = fewer wasted trips. No "
                "model wins on both -- that tradeoff is the real decision.",
        not_text="a leaderboard. There's no single 'best' bar here, on purpose.",
    )

    xgb_bal_recall = model_results["XGBoost (balanced)"]["report"]["functional needs repair"]["recall"]
    xgb_unw_recall = model_results["XGBoost (unweighted)"]["report"]["functional needs repair"]["recall"]
    xgb_bal_precision = model_results["XGBoost (balanced)"]["report"]["functional needs repair"]["precision"]
    xgb_unw_precision = model_results["XGBoost (unweighted)"]["report"]["functional needs repair"]["precision"]
    support = model_results["XGBoost (balanced)"]["report"]["functional needs repair"]["support"]
    extra_caught = max(0, round((xgb_bal_recall - xgb_unw_recall) * support))
    extra_savings = extra_caught * (DEFAULT_COST_REPLACE - DEFAULT_COST_REPAIR)

    st.info(
        f"**In plain terms:** this is the actual, measured effect of fixing the class-imbalance gap "
        f"described above. On pumps the models hadn't seen before, the unweighted XGBoost -- which "
        f"is what an earlier version of this dashboard shipped as the primary model, with class "
        f"balancing applied only to the Decision Tree baseline -- correctly flagged just "
        f"{xgb_unw_recall:.0%} of pumps that truly needed repair. Training the same XGBoost "
        f"configuration with balanced sample weights instead raises that to **{xgb_bal_recall:.0%}** "
        f"-- roughly **{extra_caught} more pumps** caught while still cheaply repairable, worth an "
        f"estimated **${extra_savings:,.0f}** in avoided full-replacement cost (a single flat "
        f"${DEFAULT_COST_REPLACE:,}/pump placeholder for this illustration only -- the Cost & "
        "Capacity Scenario page itself uses pump-type-specific replacement costs, not this flat "
        "figure). "
        f"**The cost of that gain:** precision on this class drops from {xgb_unw_precision:.0%} to "
        f"{xgb_bal_precision:.0%} -- more of what gets flagged turns out to be a false alarm. That "
        "tradeoff, not just the recall number, is why both versions stay on this leaderboard rather "
        "than quietly swapping one number for a better-looking one."
    )
    widget_purpose(
        purpose="show that fixing a cited weakness (class imbalance) in the actual deployed model, "
                "not just in the literature review, has a measurable, honestly double-sided effect.",
        shows="a calculated bridge: the recall gap between unweighted and balanced XGBoost × held-out "
              "sample size × cost-per-pump difference, alongside the precision this costs.",
        read_as="the balanced model catches more real repairs early, at the price of more false "
                "alarms -- both numbers matter, not just the one that improved.",
        not_text="a verified saving -- same scenario-estimate caveat as the cost page.",
    )

    for name, res in model_results.items():
        with st.expander(f"{name} -- full per-class table"):
            report_df = pd.DataFrame(res["report"]).T.round(3)
            report_df = report_df.loc[[c for c in class_names]]
            st.dataframe(report_df[["precision", "recall", "f1-score", "support"]], use_container_width=True)

    with st.container(border=True):
        st.markdown("**Model Accuracy (reference only)**")
        st.caption(
            "Overall accuracy isn't used as the headline number anywhere else in this dashboard -- "
            "it hides the 'needs repair' performance above under the easy majority class. Kept here "
            "for completeness."
        )
        acc_cols = st.columns(len(model_results))
        for col, (name, res) in zip(acc_cols, model_results.items()):
            col.metric(name, f"{res['accuracy']:.1%}")

    st.divider()
    st.subheader("The false-alarm vs. missed-repair tradeoff")

    # Computed live from model_results every time this page runs -- never hand-typed --
    # so these fractions can't silently go stale if the model, data, or seed ever changes.
    def _fraction_phrase(rate):
        """Turns a 0-1 rate into a human 'about N in M' phrase, picking the
        simplest fraction (smallest denominator) that's closest to the real
        value -- e.g. 0.667 -> 'about 2 in 3', not 'nearly all'."""
        if rate <= 0.02:
            return "essentially none"
        if rate >= 0.98:
            return "nearly all"
        best = None
        for m in range(2, 21):
            n = round(rate * m)
            if n == 0 or n == m:
                continue
            err = abs(n / m - rate)
            if best is None or err < best[0]:
                best = (err, n, m)
        _, n, m = best
        return f"about {n} in {m}"

    tradeoff_rows = []
    for model_name in ["XGBoost (balanced)", "XGBoost (unweighted)", "Decision Tree (unweighted)", "Decision Tree (balanced)"]:
        if model_name not in model_results:
            continue
        rpt = model_results[model_name]["report"]["functional needs repair"]
        recall = rpt["recall"]
        precision = rpt["precision"]
        false_alarm_rate = 1 - precision  # of flagged pumps, share that did NOT actually need repair
        tradeoff_rows.append(
            f"- **{model_name}**: catches {_fraction_phrase(recall)} of pumps that truly need "
            f"repair (recall = {recall:.0%}), and of the pumps it flags, "
            f"{_fraction_phrase(false_alarm_rate)} turn out to be false alarms (precision = {precision:.0%})."
        )

    st.markdown("\n".join(tradeoff_rows))
    st.markdown(
        """
**This is the actual decision a manager faces**: tolerate more false alarms to catch more real repairs
early, or tolerate missed repairs to keep trips efficient. There is no universally "correct" choice --
it depends on whether a missed repair (pump fails completely) or a wasted trip (crew cost, no fix
needed) is more expensive for that agency. Test that tradeoff with real numbers on Cost & Capacity
Scenario.
        """
    )

    st.divider()
    st.subheader("Historical validation check")
    st.caption(
        "Why this exists: this is one of the few datasets where the real, field-verified outcome is "
        "already known for every pump (it was a one-time survey, not an ongoing feed). That lets us "
        "check, once, whether the model's predictions actually resemble reality. **This is a one-time "
        "trust check, not something that needs checking repeatedly** -- the 'recorded' side of this "
        "comparison is historical and does not update, so it won't tell you anything new on a second "
        "look unless the model itself is retrained."
    )
    compare = pd.DataFrame({
        "Recorded (historical)": filtered["actual_status"].value_counts(),
        "Predicted": filtered["predicted_status"].value_counts(),
    }).fillna(0).astype(int).reset_index().rename(columns={"index": "Status"})
    compare_long = compare.melt(id_vars="Status", var_name="Source", value_name="Count")
    fig_compare = px.bar(
        compare_long, x="Status", y="Count", color="Source", barmode="group",
        color_discrete_map={"Recorded (historical)": "#17324D", "Predicted": "#247BA0"},
        template=PLOTLY_TEMPLATE,
    )
    fig_compare.update_layout(height=320, margin=dict(l=10, r=10, t=10, b=10), **PLOTLY_BG)
    st.plotly_chart(fig_compare, use_container_width=True)
    chart_note("Close bar pairs = the model matched the historically recorded outcome well for that "
                "class; a gap flags a class the model struggles with.")
    widget_purpose(
        purpose="let anyone audit, once, whether the model's output resembles real-world outcomes -- "
                "possible here only because this particular dataset happens to include ground truth.",
        shows="recorded historical counts per status next to predicted counts, both from the same "
              "out-of-fold predictions used everywhere else in this dashboard.",
        read_as="a calibration check, not an operational signal -- it answers 'should we trust this "
                "system at all,' which is a question asked once per model version, not daily.",
        not_text="a live or recurring check. The recorded side is frozen historical data and will "
                 "look the same every time you open this page.",
    )

    st.divider()
    st.subheader("External data reference | WPdx")
    st.caption(
        "This is a data-freshness check, not a live-monitoring feed -- there is no sensor telemetry "
        "here. **Refreshing this does NOT change the predictions or rankings shown elsewhere** -- "
        "those are trained and computed on Pump It Up only. This section exists to show whether that "
        "aging historical data (see the data-vintage note near the top of every page) still looks "
        "representative of current conditions."
    )
    # --- API pull status, in plain terms: did it work, and how fresh is it ---
    if wpdx_ok:
        _age = datetime.now(timezone.utc) - wpdx_fetched_at
        _hours = int(_age.total_seconds() // 3600)
        _mins = int((_age.total_seconds() % 3600) // 60)
        _age_str = f"{_hours}h {_mins}m ago" if _hours >= 1 else f"{_mins}m ago"
        _hours_left = max(0, 24 - _age.total_seconds() / 3600)
        st.success(
            f"✅ **API status: last pull succeeded**, {_age_str} "
            f"({wpdx_fetched_at.strftime('%Y-%m-%d %H:%M UTC')}). This pull is cached for 24 hours; "
            f"it will automatically pull again in about {_hours_left:.0f}h, next time this page loads "
            "after that window closes."
        )
    else:
        st.error(
            f"❌ **API status: last pull failed just now.** The core dashboard is unaffected -- its "
            f"predictions and rankings use the local historical dataset, not this feed. "
            f"Error detail: `{wpdx_error}`"
        )

    if wpdx_ok:
        live_df = wpdx_df
        if empty_state(live_df, "No live records were returned for this query."):
            pass
        else:
            lcol1, lcol2, lcol3 = st.columns(3)
            lcol1.metric("Source", "WPdx public API")
            lcol2.metric("Records pulled (Tanzania)", f"{len(live_df):,}")
            if "report_date_parsed" in live_df.columns:
                lcol3.metric("Most recent record", str(live_df["report_date_parsed"].max().date())
                             if pd.notna(live_df["report_date_parsed"].max()) else "unknown")
                st.caption(
                    f"Full date range in this pull: {live_df['report_date_parsed'].min()} to "
                    f"{live_df['report_date_parsed'].max()}. "
                    "⚠️ A pump not appearing as 'flagged' in this feed may simply mean it hasn't been "
                    "re-surveyed recently -- a stale record is not the same as a confirmed-healthy one."
                )
            if "status_clean" in live_df.columns:
                status_counts = live_df["status_clean"].value_counts().reset_index()
                status_counts.columns = ["Status", "Count"]
                fig_live = px.bar(
                    status_counts, x="Status", y="Count", color="Count",
                    color_continuous_scale=["#2A8C82", "#D8B45A", "#D18A3A", "#B94A48"],
                    template=PLOTLY_TEMPLATE,
                )
                fig_live.update_layout(height=350, margin=dict(l=10, r=10, t=10, b=10), xaxis_tickangle=-30,
                                        **PLOTLY_BG)
                st.plotly_chart(fig_live, use_container_width=True)
                chart_note("Current status breakdown of live-pulled Tanzania records, most recent first. "
                            "This is raw WPdx data shown for comparison -- it does not feed any "
                            "prediction or ranking on this dashboard.")

                st.markdown("**Does recent data still look like the data this model was trained on?**")
                st.caption(
                    "This is the direct check for whether aging (2002-2013) training data can still "
                    "justify this model's predictions: historical status distribution, side-by-side "
                    "with the current WPdx distribution, on the same 3-class scale. WPdx's own labels "
                    "(e.g. 'needs repair', 'dry season', 'not in use') don't match the training set's "
                    "labels word-for-word -- they are mapped onto the closest honest equivalent, and any "
                    "label with no real equivalent is excluded rather than guessed, so this comparison "
                    "never silently overstates its own coverage."
                )
                class_order = list(class_names)
                hist_pct = (
                    results_df["actual_status"].value_counts(normalize=True) * 100
                ).reindex(class_order).fillna(0)
                live_mapped = live_df["status_clean"].apply(map_wpdx_status)
                live_pct_all = (live_mapped.value_counts(normalize=True) * 100)
                unmapped_share = live_pct_all.get("Other / not comparable", 0.0)
                live_pct = live_pct_all.reindex(class_order).fillna(0)

                vintage_compare = pd.DataFrame({
                    "Historical (2002-2013)": hist_pct,
                    "Current (WPdx live)": live_pct,
                }).reset_index().rename(columns={"index": "Status"})
                vintage_compare_long = vintage_compare.melt(
                    id_vars="Status", var_name="Source", value_name="Share (%)"
                )
                fig_vintage_compare = px.bar(
                    vintage_compare_long, x="Status", y="Share (%)", color="Source", barmode="group",
                    color_discrete_map={
                        "Historical (2002-2013)": "#17324D",
                        "Current (WPdx live)": "#2A8C82",
                    },
                    template=PLOTLY_TEMPLATE,
                )
                fig_vintage_compare.update_layout(
                    height=350, margin=dict(l=10, r=10, t=10, b=10), **PLOTLY_BG
                )
                st.plotly_chart(fig_vintage_compare, use_container_width=True)
                chart_note(
                    f"Bars close together per status = current conditions still resemble the training "
                    f"era; a widening gap would flag that the model may need retraining on newer data. "
                    f"{unmapped_share:.0f}% of this WPdx pull used status wording with no honest "
                    "equivalent in the 3-class taxonomy (e.g. 'dry season', 'not in use') and is "
                    "excluded from the percentages above, not forced into a nearest-sounding bucket."
                )
            if "public_data_source" in live_df.columns:
                st.caption(
                    f"Contributor diversity: {live_df['public_data_source'].nunique()} distinct sources "
                    f"(top source accounts for {live_df['public_data_source'].value_counts().iloc[0] / len(live_df):.0%} of rows) "
                    "-- noted because a feed dominated by one contributor can look misleadingly uniform."
                )
    widget_purpose(
        purpose="prove the 'live data' claim is honest by stating plainly what it does and does not do.",
        shows="source, record count, most recent date, and a status breakdown from a live WPdx pull.",
        read_as="a data-currency check -- it independently confirms the class-imbalance finding on "
                "fresher data.",
        not_text="live sensor telemetry, and it does NOT feed the trained model or rankings anywhere "
                 "else in this dashboard.",
    )

    st.divider()
    st.subheader("Data Quality -- Missing Values (before cleaning)")
    raw_check = pd.read_csv("training_set_values.csv")
    missing_pct = (raw_check.isnull().mean() * 100).round(1)
    missing_pct = missing_pct[missing_pct > 0].sort_values(ascending=False)
    if len(missing_pct):
        fig_missing = px.bar(
            x=missing_pct.values, y=missing_pct.index, orientation="h",
            labels={"x": "% Missing", "y": "Column"},
            color=missing_pct.values, color_continuous_scale=["#2A9D8F", "#E8C547", "#C94C4C"],
            template=PLOTLY_TEMPLATE,
        )
        fig_missing.update_layout(height=max(250, 24 * len(missing_pct)), margin=dict(l=10, r=10, t=10, b=10),
                                   coloraxis_showscale=False, **PLOTLY_BG)
        st.plotly_chart(fig_missing, use_container_width=True)
        chart_note("Percent of rows missing a value in that raw column, before our cleaning step "
                    "filled or dropped them. Longer bar = more missing data in that original column.")
        widget_purpose(
            purpose="back the cleaning decisions made earlier with actual evidence.",
            shows="percent of rows missing a value in each raw column, before any cleaning.",
            read_as="a transparency check -- longer bar means more missing data, which justified the "
                    "imputation choice made for that column.",
            not_text="missing data in the cleaned dataset the model actually trains on.",
        )
    else:
        st.info("No missing values in the raw feature columns.")

    st.divider()
    st.subheader("Asset-level data extract")
    PREVIEW_ROWS = 500
    if len(filtered) > PREVIEW_ROWS:
        st.caption(f"Showing the first {PREVIEW_ROWS:,} of {len(filtered):,} rows in this filter scope "
                    "(kept short so the page stays readable -- use the download button for the full set).")
        st.dataframe(filtered.head(PREVIEW_ROWS), use_container_width=True)
    else:
        st.dataframe(filtered, use_container_width=True)

    csv_export = filtered.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Export filtered asset data (CSV)",
        data=csv_export,
        file_name="pump_dss_filtered_export.csv",
        mime="text/csv",
    )

    # ============================================================
    # CHAPTER 4 DATA EXPORT
    # ============================================================
    # Produces the exact numbers behind every results table in Chapter 4,
    # computed by this exact code path (not hand-typed off a screenshot),
    # bundled as one CSV zip: model comparison + bootstrap CI, confusion
    # matrix for the production model, AHP sensitivity, a multi-scenario
    # cost table, and travel/logistics for the 3 most-flagged districts.
    st.divider()
    st.subheader("Export data for Chapter 4 (Results & Discussion)")
    st.caption(
        "One click produces a zip of CSVs -- computed live, by this app, from this run -- so every "
        "number quoted in the written chapter can be traced back to this exact pipeline rather than "
        "retyped off a screenshot."
    )

    if st.button("Build Chapter 4 data export"):
        with st.spinner("Computing model comparison, AHP sensitivity, cost scenarios, and travel logistics..."):

            # ---- 1. Model comparison, with bootstrap CI on accuracy ----
            X_full = results_df[FEATURES].copy()
            for col in CATEGORICAL:
                X_full[col] = LabelEncoder().fit_transform(X_full[col])
            y_full_enc = LabelEncoder().fit_transform(results_df[TARGET])
            _, X_test_re, _, y_test_re = train_test_split(
                X_full, y_full_enc, test_size=0.2, random_state=42, stratify=y_full_enc
            )
            rng = np.random.default_rng(42)
            model_rows = []
            for name, res in model_results.items():
                preds = res["model"].predict(X_test_re)
                boot_accs = []
                n = len(y_test_re)
                for _ in range(1000):
                    idx = rng.integers(0, n, n)
                    boot_accs.append(accuracy_score(
                        np.asarray(y_test_re)[idx], np.asarray(preds)[idx]
                    ))
                lo, hi = np.percentile(boot_accs, [2.5, 97.5])
                rpt = res["report"]
                nr = rpt.get("functional needs repair", {})
                model_rows.append({
                    "Model": name,
                    "Accuracy": round(res["accuracy"], 4),
                    "Accuracy 95% CI low": round(lo, 4),
                    "Accuracy 95% CI high": round(hi, 4),
                    "Needs-repair Precision": round(nr.get("precision", np.nan), 4),
                    "Needs-repair Recall": round(nr.get("recall", np.nan), 4),
                    "Needs-repair F1": round(nr.get("f1-score", np.nan), 4),
                    "Macro F1": round(rpt["macro avg"]["f1-score"], 4),
                })
            model_comparison_df = pd.DataFrame(model_rows)

            # ---- 2. Confusion matrix for the production model (OOF) ----
            confusion_matrix_df = pd.crosstab(
                results_df["actual_status"], results_df["predicted_status"],
                rownames=["Actual"], colnames=["Predicted (OOF, XGBoost balanced)"],
            )

            # ---- 3. AHP sensitivity (top-N overlap + rank correlation) ----
            ahp_flagged = results_df[results_df["predicted_status"] == "functional needs repair"].copy()
            ahp_scenarios = {
                "Current (Population-dominant)": {"population": 0.75, "age": 0.25},
                "Equal weights (no criterion favored)": {"population": 0.5, "age": 0.5},
                "Age-first (Age-dominant)": {"population": 0.25, "age": 0.75},
            }
            for name, w in ahp_scenarios.items():
                ahp_flagged[f"score__{name}"] = _ahp_score_vector(ahp_flagged, w)
            baseline_name = "Current (Population-dominant)"
            N = min(500, len(ahp_flagged))
            baseline_top = set(ahp_flagged.nlargest(N, f"score__{baseline_name}")["id"])
            ahp_rows = []
            for name in ahp_scenarios:
                this_top = set(ahp_flagged.nlargest(N, f"score__{name}")["id"])
                overlap = len(this_top & baseline_top)
                rho = ahp_flagged[f"score__{baseline_name}"].corr(
                    ahp_flagged[f"score__{name}"], method="spearman"
                )
                ahp_rows.append({
                    "Scenario": name,
                    "Population weight": ahp_scenarios[name]["population"],
                    "Age weight": ahp_scenarios[name]["age"],
                    f"Top-{N} overlap with baseline": f"{overlap}/{N}",
                    f"Top-{N} overlap %": round(overlap / N, 4),
                    "Spearman rho vs. baseline": round(rho, 4),
                })
            ahp_sensitivity_df = pd.DataFrame(ahp_rows)

            # ---- 4. Multi-scenario cost table (national level) ----
            # Replacement cost here uses the same pump-type-aware lookup as
            # the live Cost & Capacity Scenario page (handpump vs. motorized
            # vs. other), at that page's default values, so this export
            # matches what the dashboard itself shows rather than reverting
            # to a single flat replacement figure.
            results_df = results_df.copy()
            results_df["replace_cost"] = replacement_cost_series(
                results_df["extraction_type"], DEFAULT_COST_REPLACE_HANDPUMP,
                DEFAULT_COST_REPLACE_MOTORIZED, DEFAULT_COST_REPLACE,
            )
            cost_rows = []
            flagged_national = results_df[results_df["predicted_status"] == "functional needs repair"].sort_values(
                "ahp_priority_score", ascending=False
            )
            for crews_s in [1, 3, 5, 10]:
                for horizon_s in [6, 12, 24]:
                    capacity_s = crews_s * 8 * horizon_s  # 8 repairs/crew/month default
                    reached_s = flagged_national.head(int(capacity_s))
                    unreached_s = flagged_national.iloc[int(capacity_s):]
                    triage_total_s = (
                        len(reached_s) * DEFAULT_COST_REPAIR + unreached_s["replace_cost"].sum()
                    )
                    blanket_total_s = results_df["replace_cost"].sum()
                    cost_rows.append({
                        "Crews": crews_s,
                        "Horizon (months)": horizon_s,
                        "Capacity (repairs)": capacity_s,
                        "Flagged pumps": len(flagged_national),
                        "Reached in time": len(reached_s),
                        "Not reached": len(unreached_s),
                        "Predictive Triage total (USD)": triage_total_s,
                        "Blanket Replacement total (USD)": blanket_total_s,
                        "Triage cheaper?": triage_total_s < blanket_total_s,
                    })
            cost_scenarios_df = pd.DataFrame(cost_rows)

            # ---- 5. Travel & logistics for the 3 most-flagged districts ----
            district_flag_counts = (
                results_df[results_df["predicted_status"] == "functional needs repair"]
                .groupby("lga").size().sort_values(ascending=False)
            )
            travel_rows = []
            for district in district_flag_counts.head(3).index:
                d_flagged = results_df[
                    (results_df["lga"] == district)
                    & (results_df["predicted_status"] == "functional needs repair")
                    & (results_df["longitude"] >= MIN_VALID_LONGITUDE)
                ]
                if len(d_flagged) < 2:
                    continue
                route_df, legs = nearest_neighbor_route(
                    d_flagged[["id", "latitude", "longitude", "lga"]]
                )
                total_km = sum(legs) * DEFAULT_ROAD_CIRCUITY_FACTOR
                travel_rows.append({
                    "District (LGA)": district,
                    "Flagged pumps (geocoded)": len(route_df),
                    "Total route distance, circuity-adjusted (km)": round(total_km, 1),
                    "Circuity factor applied": DEFAULT_ROAD_CIRCUITY_FACTOR,
                    "Avg distance between stops (km)": round(total_km / max(len(route_df) - 1, 1), 2),
                    "Estimated travel time (hrs)": round(total_km / DEFAULT_TRAVEL_SPEED_KMH, 1),
                    "Estimated travel cost (USD)": round(total_km * DEFAULT_COST_PER_KM, 2),
                })
            travel_logistics_df = pd.DataFrame(travel_rows)

            # ---- bundle everything into one zip ----
            buf = io.BytesIO()
            with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
                zf.writestr("01_model_comparison.csv", model_comparison_df.to_csv(index=False))
                zf.writestr("02_confusion_matrix.csv", confusion_matrix_df.to_csv())
                zf.writestr("03_ahp_sensitivity.csv", ahp_sensitivity_df.to_csv(index=False))
                zf.writestr("04_cost_scenarios.csv", cost_scenarios_df.to_csv(index=False))
                zf.writestr("05_travel_logistics_top3_districts.csv", travel_logistics_df.to_csv(index=False))
            buf.seek(0)

            st.success("Export ready -- numbers computed live from this run.")
            st.dataframe(model_comparison_df, use_container_width=True, hide_index=True)
            st.dataframe(ahp_sensitivity_df, use_container_width=True, hide_index=True)
            st.download_button(
                label="Download Chapter 4 data export (ZIP of 5 CSVs)",
                data=buf,
                file_name="chapter4_data_export.zip",
                mime="application/zip",
            )
