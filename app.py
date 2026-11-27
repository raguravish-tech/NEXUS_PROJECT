import base64

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

from sklearn.datasets import fetch_california_housing
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split


# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="NEXUS | Property Valuation",
    page_icon="⌂",
    layout="wide",
    initial_sidebar_state="expanded",
)

ACCENT = "#67e8f9"
MUTED = "#8b98a9"
TEXT = "#e6edf6"


# ============================================================
# BACKGROUND (video if present, gradient fallback)
# NOTE: HTML passed to st.markdown must have no blank lines and no
# 4-space indents, otherwise Markdown renders it as a code block.
# ============================================================

def set_background(video_file):
    try:
        with open(video_file, "rb") as f:
            video_b64 = base64.b64encode(f.read()).decode()

        st.markdown(
            f"""
<video autoplay muted loop playsinline id="bg-video"><source src="data:video/mp4;base64,{video_b64}" type="video/mp4"></video>
<div id="bg-overlay"></div>
<style>
#bg-video {{
    position: fixed; right: 0; bottom: 0;
    min-width: 100%; min-height: 100%;
    object-fit: cover; z-index: -100;
    filter: brightness(0.42) saturate(1.1) contrast(1.05);
}}
#bg-overlay {{
    position: fixed; inset: 0; z-index: -99; pointer-events: none;
    background:
        radial-gradient(ellipse at 50% 0%, rgba(7, 11, 18, 0.15), rgba(7, 11, 18, 0.75) 80%),
        linear-gradient(rgba(7, 11, 18, 0.30), rgba(7, 11, 18, 0.55));
}}
</style>
""",
            unsafe_allow_html=True,
        )
    except FileNotFoundError:
        st.markdown(
            """
<style>
.stApp {
    background:
        radial-gradient(900px circle at 10% -10%, rgba(103, 232, 249, 0.10), transparent 60%),
        radial-gradient(800px circle at 100% 110%, rgba(129, 140, 248, 0.10), transparent 60%),
        #070b12;
}
</style>
""",
            unsafe_allow_html=True,
        )


set_background("background.mp4")


# ============================================================
# STYLES
# ============================================================

st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;600;700&family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@400;500&display=swap');

:root {
    --accent: #67e8f9;
    --text: #e6edf6;
    --muted: #8b98a9;
    --line: rgba(255, 255, 255, 0.08);
    --panel: rgba(12, 18, 30, 0.55);
}

/* ---------- base ---------- */
.stApp { background: transparent; color: var(--text); font-family: 'Inter', sans-serif; }
header[data-testid="stHeader"] { background: transparent; }
#MainMenu, footer { visibility: hidden; }
.block-container { max-width: 1240px; padding-top: 2.2rem; padding-bottom: 4rem; }

h1, h2, h3, h4 { font-family: 'Space Grotesk', sans-serif !important; color: var(--text) !important; letter-spacing: -0.01em; }
h2 { font-size: 1.25rem !important; font-weight: 600 !important; }
h3 { font-size: 0.95rem !important; font-weight: 500 !important; color: var(--muted) !important; }

/* ---------- sidebar (translucent glass) ---------- */
[data-testid="stSidebar"] {
    background: rgba(8, 12, 20, 0.38);
    backdrop-filter: blur(20px) saturate(140%);
    -webkit-backdrop-filter: blur(20px) saturate(140%);
    border-right: 1px solid var(--line);
}
[data-testid="stSidebar"] > div:first-child { background: transparent; }
[data-testid="stSidebar"] p, [data-testid="stSidebar"] label { color: #b6c2d1; font-size: 0.85rem; }
[data-testid="stSidebar"] hr { border-color: var(--line); }

.brand { display: flex; align-items: center; gap: 10px; font-family: 'Space Grotesk', sans-serif;
         font-weight: 700; letter-spacing: 0.22em; font-size: 0.95rem; color: var(--text); }
.brand-mark { width: 10px; height: 10px; border: 1.5px solid var(--accent); transform: rotate(45deg); }
.side-title { font-family: 'JetBrains Mono', monospace; font-size: 0.68rem; letter-spacing: 0.16em;
              text-transform: uppercase; color: var(--muted); margin: 1.4rem 0 0.4rem 0; }

/* ---------- sliders / select ---------- */
[data-testid="stSlider"] { margin-bottom: 0.4rem; }
[data-baseweb="slider"] [role="slider"] { background-color: var(--accent) !important; border-color: var(--accent) !important; box-shadow: none !important; }
[data-testid="stSliderThumbValue"], [data-testid="stSliderTickBarMin"], [data-testid="stSliderTickBarMax"] {
    font-family: 'JetBrains Mono', monospace; font-size: 0.72rem; color: var(--accent) !important; }
[data-baseweb="select"] > div { background: rgba(255, 255, 255, 0.04) !important; border: 1px solid var(--line) !important; border-radius: 8px; }

/* ---------- top bar ---------- */
.topbar { display: flex; justify-content: space-between; align-items: center; padding-bottom: 1.1rem;
          border-bottom: 1px solid var(--line); margin-bottom: 1.8rem; }
.status { display: flex; align-items: center; gap: 8px; font-family: 'JetBrains Mono', monospace;
          font-size: 0.7rem; letter-spacing: 0.08em; color: var(--muted); text-transform: uppercase; }
.dot { width: 6px; height: 6px; border-radius: 50%; background: #34d399; box-shadow: 0 0 0 3px rgba(52, 211, 153, 0.18); }
.page-title { font-family: 'Space Grotesk', sans-serif; font-size: 2rem; font-weight: 600; margin: 0; letter-spacing: -0.02em; }
.page-sub { color: var(--muted); font-size: 0.92rem; margin: 0.3rem 0 1.6rem 0; }

/* ---------- hero valuation card ---------- */
.hero { background: var(--panel); border: 1px solid var(--line); border-radius: 14px; padding: 1.8rem 2rem 1.6rem 2rem;
        backdrop-filter: blur(16px); -webkit-backdrop-filter: blur(16px); margin-bottom: 1.2rem; position: relative; overflow: hidden; }
.hero::before { content: ""; position: absolute; left: 0; top: 0; bottom: 0; width: 2px;
                background: linear-gradient(var(--accent), transparent); }
.hero-top { display: flex; justify-content: space-between; align-items: center; }
.eyebrow { font-family: 'JetBrains Mono', monospace; font-size: 0.7rem; letter-spacing: 0.16em; text-transform: uppercase; color: var(--muted); }
.pill { font-family: 'JetBrains Mono', monospace; font-size: 0.65rem; letter-spacing: 0.1em; text-transform: uppercase;
        padding: 3px 9px; border: 1px solid var(--line); border-radius: 999px; color: var(--muted); }
.hero-price { font-family: 'Space Grotesk', sans-serif; font-weight: 600; font-size: 3.6rem; line-height: 1.1;
              letter-spacing: -0.03em; margin: 0.7rem 0 0.2rem 0; color: #fff; font-variant-numeric: tabular-nums; }
.hero-sub { font-size: 0.88rem; color: var(--muted); }
.delta { font-family: 'JetBrains Mono', monospace; font-size: 0.8rem; margin-right: 6px; }
.delta.up { color: #6ee7b7; }
.delta.down { color: #fca5a5; }

.range { margin-top: 1.6rem; }
.range-track { position: relative; height: 4px; border-radius: 4px;
               background: linear-gradient(90deg, rgba(103, 232, 249, 0.15), rgba(103, 232, 249, 0.55), rgba(103, 232, 249, 0.15)); }
.range-marker { position: absolute; top: 50%; width: 12px; height: 12px; border-radius: 50%; background: #fff;
                border: 2px solid var(--accent); transform: translate(-50%, -50%); }
.range-labels { display: flex; justify-content: space-between; margin-top: 0.7rem;
                font-family: 'JetBrains Mono', monospace; font-size: 0.72rem; color: var(--muted); }

/* ---------- metrics ---------- */
[data-testid="stMetric"] { background: var(--panel); border: 1px solid var(--line); border-radius: 12px; padding: 1rem 1.2rem;
                           backdrop-filter: blur(14px); -webkit-backdrop-filter: blur(14px); }
[data-testid="stMetricLabel"] p { font-family: 'JetBrains Mono', monospace; font-size: 0.66rem !important;
                                  letter-spacing: 0.14em; text-transform: uppercase; color: var(--muted) !important; }
[data-testid="stMetricValue"] { font-family: 'Space Grotesk', sans-serif; font-weight: 600; font-size: 1.55rem !important; color: var(--text) !important; }

/* ---------- tabs ---------- */
button[data-baseweb="tab"] { font-family: 'Inter', sans-serif; font-size: 0.88rem; color: var(--muted); background: transparent; }
button[data-baseweb="tab"][aria-selected="true"] { color: var(--text); }
[data-baseweb="tab-highlight"] { background-color: var(--accent) !important; height: 2px !important; }
[data-baseweb="tab-border"] { background-color: var(--line) !important; }

/* ---------- spec tables ---------- */
.panel-title { font-family: 'JetBrains Mono', monospace; font-size: 0.7rem; letter-spacing: 0.16em; text-transform: uppercase;
               color: var(--muted); margin: 0.4rem 0 0.7rem 0; }
table.spec { width: 100%; border-collapse: collapse; background: var(--panel); border: 1px solid var(--line);
             border-radius: 12px; overflow: hidden; backdrop-filter: blur(14px); -webkit-backdrop-filter: blur(14px); }
table.spec td { padding: 0.75rem 1rem; border-bottom: 1px solid var(--line); font-size: 0.88rem; }
table.spec tr:last-child td { border-bottom: none; }
table.spec td:first-child { color: var(--muted); }
table.spec td:last-child { text-align: right; font-family: 'JetBrains Mono', monospace; color: var(--text); }

/* ---------- expander / misc ---------- */
[data-testid="stExpander"] { background: var(--panel); border: 1px solid var(--line); border-radius: 12px; }
.note { color: var(--muted); font-size: 0.82rem; line-height: 1.6; }
.footer { text-align: center; color: #4b5a6b; font-family: 'JetBrains Mono', monospace; font-size: 0.68rem;
          letter-spacing: 0.14em; text-transform: uppercase; margin-top: 3rem; }
</style>
""",
    unsafe_allow_html=True,
)


# ============================================================
# MODEL
# ============================================================

@st.cache_resource
def load_and_train_model():
    housing = fetch_california_housing(as_frame=True)
    df = housing.frame

    X = df.drop("MedHouseVal", axis=1)
    y = df["MedHouseVal"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = RandomForestRegressor(
        n_estimators=100, max_depth=15, random_state=42, n_jobs=-1
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    return model, list(X.columns), mae, r2, df


model, feature_names, mae, r2, df = load_and_train_model()
market_median = df["MedHouseVal"].median() * 100000


# ============================================================
# SIDEBAR
# ============================================================

st.sidebar.markdown(
    '<div class="brand"><span class="brand-mark"></span>NEXUS</div>',
    unsafe_allow_html=True,
)

st.sidebar.markdown('<div class="side-title">Property</div>', unsafe_allow_html=True)

med_inc = st.sidebar.slider(
    "Household income (× $10k)", 0.5, 15.0, 3.8, 0.1,
    help="Median household income of the area, in units of $10,000.",
)
house_age = st.sidebar.slider("Property age (years)", 1.0, 52.0, 28.0, 1.0)
ave_rooms = st.sidebar.slider("Average rooms", 1.0, 15.0, 5.5, 0.1)
ave_bedrms = st.sidebar.slider("Average bedrooms", 0.5, 5.0, 1.0, 0.1)

st.sidebar.markdown('<div class="side-title">Neighbourhood</div>', unsafe_allow_html=True)

population = st.sidebar.slider("Area population", 3, 40000, 1400, 100)
ave_occup = st.sidebar.slider("Average occupancy", 0.5, 20.0, 3.0, 0.1)

st.sidebar.markdown('<div class="side-title">Location</div>', unsafe_allow_html=True)

location_data = {
    "Southern California": (34.2, -118.2),
    "Central California": (36.7, -119.7),
    "Northern California": (38.6, -121.5),
}
location = st.sidebar.selectbox("Region", list(location_data.keys()))
latitude, longitude = location_data[location]


# ============================================================
# PREDICTION
# ============================================================

input_data = pd.DataFrame(
    {
        "MedInc": [med_inc],
        "HouseAge": [house_age],
        "AveRooms": [ave_rooms],
        "AveBedrms": [ave_bedrms],
        "Population": [population],
        "AveOccup": [ave_occup],
        "Latitude": [latitude],
        "Longitude": [longitude],
    }
)

predicted_price = model.predict(input_data)[0] * 100000

# Spread of the individual trees -> a practical "model range" (10th-90th percentile)
tree_preds = np.array(
    [t.predict(input_data.to_numpy())[0] for t in model.estimators_]
) * 100000
low, high = np.percentile(tree_preds, [10, 90])

marker_pos = 50 if high == low else float(np.clip((predicted_price - low) / (high - low), 0, 1)) * 100
delta_pct = (predicted_price / market_median - 1) * 100
delta_cls = "up" if delta_pct >= 0 else "down"
delta_arrow = "▲" if delta_pct >= 0 else "▼"


# ============================================================
# HEADER
# ============================================================

st.markdown(
    '<div class="topbar">'
    '<div class="brand"><span class="brand-mark"></span>NEXUS</div>'
    '<div class="status"><span class="dot"></span>Model online · Random Forest · 100 trees</div>'
    "</div>",
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="page-title">Property valuation</div>'
    '<div class="page-sub">Estimate median property value from neighbourhood and building characteristics.</div>',
    unsafe_allow_html=True,
)


# ============================================================
# HERO CARD
# ============================================================

st.markdown(
    f"""
<div class="hero">
<div class="hero-top"><span class="eyebrow">Estimated market value</span><span class="pill">{location}</span></div>
<div class="hero-price">${predicted_price:,.0f}</div>
<div class="hero-sub"><span class="delta {delta_cls}">{delta_arrow} {abs(delta_pct):.1f}%</span>versus the dataset median of ${market_median:,.0f}</div>
<div class="range">
<div class="range-track"><div class="range-marker" style="left:{marker_pos:.1f}%"></div></div>
<div class="range-labels"><span>${low:,.0f}</span><span>Model range (10th–90th percentile)</span><span>${high:,.0f}</span></div>
</div>
</div>
""",
    unsafe_allow_html=True,
)


# ============================================================
# METRICS
# ============================================================

m1, m2, m3, m4 = st.columns(4)
m1.metric("Model fit (R²)", f"{r2:.3f}")
m2.metric("Avg. error (MAE)", f"${mae * 100000:,.0f}")
m3.metric("Range width", f"±${(high - low) / 2:,.0f}")
m4.metric("Region", location.replace(" California", ""))

st.markdown("<div style='height:1.2rem'></div>", unsafe_allow_html=True)


# ============================================================
# HELPERS
# ============================================================

def spec_table(rows):
    body = "".join(f"<tr><td>{k}</td><td>{v}</td></tr>" for k, v in rows)
    return f'<table class="spec"><tbody>{body}</tbody></table>'


def style_axes(fig, ax):
    fig.patch.set_alpha(0)
    ax.set_facecolor("none")
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(colors=MUTED, labelsize=9, length=0)
    ax.xaxis.label.set_color(MUTED)
    ax.yaxis.label.set_color(MUTED)
    ax.grid(axis="y" if False else "both", color="white", alpha=0.05, linewidth=0.8)
    ax.set_axisbelow(True)


# ============================================================
# TABS
# ============================================================

tab_inputs, tab_drivers, tab_about = st.tabs(["Input summary", "Drivers", "About the model"])


# ---------- INPUT SUMMARY ----------
with tab_inputs:
    c1, c2 = st.columns(2, gap="large")

    with c1:
        st.markdown('<div class="panel-title">Property</div>', unsafe_allow_html=True)
        st.markdown(
            spec_table(
                [
                    ("Household income", f"${med_inc * 10000:,.0f}"),
                    ("Property age", f"{house_age:.0f} years"),
                    ("Average rooms", f"{ave_rooms:.1f}"),
                    ("Average bedrooms", f"{ave_bedrms:.1f}"),
                ]
            ),
            unsafe_allow_html=True,
        )

    with c2:
        st.markdown('<div class="panel-title">Neighbourhood</div>', unsafe_allow_html=True)
        st.markdown(
            spec_table(
                [
                    ("Region", location),
                    ("Area population", f"{population:,}"),
                    ("Average occupancy", f"{ave_occup:.1f}"),
                    ("Coordinates", f"{latitude:.1f}, {longitude:.1f}"),
                ]
            ),
            unsafe_allow_html=True,
        )


# ---------- DRIVERS ----------
with tab_drivers:
    d1, d2 = st.columns(2, gap="large")

    # Feature importance
    with d1:
        st.markdown('<div class="panel-title">What drives the price</div>', unsafe_allow_html=True)

        labels = {
            "MedInc": "Household income",
            "HouseAge": "Property age",
            "AveRooms": "Avg. rooms",
            "AveBedrms": "Avg. bedrooms",
            "Population": "Population",
            "AveOccup": "Avg. occupancy",
            "Latitude": "Latitude",
            "Longitude": "Longitude",
        }

        imp = (
            pd.DataFrame(
                {"Feature": [labels[f] for f in feature_names], "Importance": model.feature_importances_}
            )
            .sort_values("Importance")
            .reset_index(drop=True)
        )

        fig, ax = plt.subplots(figsize=(6, 4.2))
        colors = ["#2b3a4d"] * len(imp)
        colors[-1] = ACCENT
        ax.barh(imp["Feature"], imp["Importance"] * 100, color=colors, height=0.62)
        ax.set_xlabel("Share of model importance (%)")
        style_axes(fig, ax)
        ax.grid(axis="y", alpha=0)
        st.pyplot(fig, use_container_width=True)

    # Sensitivity to income
    with d2:
        st.markdown('<div class="panel-title">Sensitivity to household income</div>', unsafe_allow_html=True)

        grid = np.linspace(0.5, 15.0, 40)
        sweep = pd.concat([input_data] * len(grid), ignore_index=True)
        sweep["MedInc"] = grid
        sweep_prices = model.predict(sweep) * 100000 / 1000

        fig2, ax2 = plt.subplots(figsize=(6, 4.2))
        ax2.plot(grid * 10, sweep_prices, color=ACCENT, linewidth=2)
        ax2.fill_between(grid * 10, sweep_prices, sweep_prices.min(), color=ACCENT, alpha=0.08)
        ax2.scatter([med_inc * 10], [predicted_price / 1000], color="white", edgecolor=ACCENT, linewidth=2, s=60, zorder=5)
        ax2.set_xlabel("Household income ($ thousands)")
        ax2.set_ylabel("Estimated value ($ thousands)")
        style_axes(fig2, ax2)
        st.pyplot(fig2, use_container_width=True)

    st.markdown(
        '<div class="note">Left: how much each input contributes to the model overall. '
        "Right: how the estimate changes as income varies, with all other inputs held at your current values.</div>",
        unsafe_allow_html=True,
    )


# ---------- ABOUT ----------
with tab_about:
    st.markdown(
        """
<div class="note">
This tool uses a Random Forest regression model trained on the California Housing dataset from Scikit-learn
(1990 census block groups), using an 80/20 train/test split.<br><br>
<b style="color:#e6edf6">Model range.</b> The range shown is the 10th–90th percentile of the predictions made by the individual trees in the forest.
It reflects model disagreement, not a guaranteed price interval.<br><br>
<b style="color:#e6edf6">Limitations.</b> Values in this dataset are capped at roughly $500,000, so the model cannot predict above that level.
Prices reflect 1990 census-era data, and each region is represented by a single central coordinate.
Treat results as an illustrative estimate, not an appraisal.
</div>
""",
        unsafe_allow_html=True,
    )


# ============================================================
# FOOTER
# ============================================================

st.markdown(
    '<div class="footer">NEXUS · Machine learning valuation</div>',
    unsafe_allow_html=True,
)