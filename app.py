import streamlit as st
import pickle
import json
import pandas as pd
import warnings

warnings.filterwarnings("ignore")

MODEL_PATH = "bangalore_house_prediction.pickle"
COLUMNS_PATH = "columns.json"

st.set_page_config(
    page_title="Bengaluru House Price Predictor",
    page_icon="🏠",
    layout="centered",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@700;800&family=DM+Sans:wght@400;500;600&display=swap');

:root {
    --bg-canvas: #0b0f1a;
    --bg-surface: #141b2d;
    --bg-elevated: #1b2338;
    --bg-hover: #232d46;
    --border-subtle: #28334d;
    --border-focus: #f97316;
    --text-primary: #f1f5f9;
    --text-secondary: #94a3b8;
    --text-on-card-muted: #94a3b8;
    --accent: #f97316;
    --accent-hover: #ea580c;
    --accent-glow: rgba(249, 115, 22, 0.22);
}

/* ── global & browser surfaces ── */
html, body, [class*="css"] {
    font-family: 'DM Sans', -apple-system, BlinkMacSystemFont, sans-serif !important;
    color: var(--text-primary);
}
.stApp {
    background: var(--bg-canvas) !important;
}
::selection {
    background: rgba(249, 115, 22, 0.28);
    color: #ffffff;
}
::-webkit-scrollbar {
    width: 8px;
    height: 8px;
}
::-webkit-scrollbar-track {
    background: var(--bg-canvas);
}
::-webkit-scrollbar-thumb {
    background: var(--border-subtle);
    border-radius: 999px;
}
::-webkit-scrollbar-thumb:hover {
    background: #3b4a6b;
}

/* ── hide streamlit chrome ── */
footer, #MainMenu, header[data-testid="stHeader"] {
    visibility: hidden;
    height: 0;
}

/* ── main container ── */
.block-container {
    padding: 2rem 1.25rem 2.5rem 1.25rem !important;
    max-width: 680px !important;
}

/* ── hero ── */
.hero-wrap {
    text-align: center;
    margin-bottom: 1.75rem;
}
.hero-mark {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 44px;
    height: 44px;
    border-radius: 12px;
    background: rgba(249, 115, 22, 0.12);
    border: 1px solid rgba(249, 115, 22, 0.28);
    margin-bottom: 0.9rem;
}
.hero-title {
    font-family: 'Syne', sans-serif;
    font-size: clamp(1.75rem, 6.2vw, 2.65rem);
    font-weight: 800;
    color: #ffffff;
    line-height: 1.12;
    letter-spacing: -0.025em;
    text-wrap: balance;
    margin: 0 0 0.5rem 0;
}
.hero-title span {
    color: var(--accent);
}
.hero-sub {
    color: var(--text-secondary);
    font-size: clamp(0.82rem, 2.4vw, 0.92rem);
    line-height: 1.5;
    margin: 0;
    font-variant-numeric: tabular-nums;
}

/* ── form shell ── */
[data-testid="stForm"] {
    background: var(--bg-surface) !important;
    border: 1px solid var(--border-subtle) !important;
    border-radius: 18px !important;
    padding: 1.35rem 1.35rem 1.4rem 1.35rem !important;
    box-shadow: 0 12px 32px -12px rgba(0, 0, 0, 0.55) !important;
}

/* ── widget labels ── */
label,
.stSelectbox label,
.stNumberInput label,
[data-testid="stWidgetLabel"] p {
    color: #e2e8f0 !important;
    font-size: 0.875rem !important;
    font-weight: 500 !important;
    letter-spacing: 0.01em !important;
    margin-bottom: 0.35rem !important;
}

/* ── selectbox ── */
.stSelectbox [data-baseweb="select"] > div {
    background-color: var(--bg-elevated) !important;
    border: 1px solid var(--border-subtle) !important;
    border-radius: 12px !important;
    color: var(--text-primary) !important;
    min-height: 48px !important;
    transition: border-color 0.15s ease, box-shadow 0.15s ease !important;
}
.stSelectbox [data-baseweb="select"] > div:hover {
    border-color: #3b4a6b !important;
}
.stSelectbox [data-baseweb="select"] > div:focus-within {
    border-color: var(--border-focus) !important;
    box-shadow: 0 0 0 3px var(--accent-glow) !important;
}
.stSelectbox svg {
    fill: var(--text-secondary) !important;
}

/* ── dropdown popover portal ── */
[data-baseweb="popover"],
[data-baseweb="menu"],
ul[data-testid="stSelectboxVirtualDropdown"] {
    background-color: var(--bg-elevated) !important;
    border: 1px solid var(--border-subtle) !important;
    border-radius: 12px !important;
    box-shadow: 0 16px 36px -8px rgba(0, 0, 0, 0.65) !important;
}
[data-baseweb="menu"] li,
ul[data-testid="stSelectboxVirtualDropdown"] li {
    color: var(--text-primary) !important;
    font-size: 0.92rem !important;
}
[data-baseweb="menu"] li:hover,
[data-baseweb="menu"] li[aria-selected="true"],
ul[data-testid="stSelectboxVirtualDropdown"] li:hover,
ul[data-testid="stSelectboxVirtualDropdown"] li[aria-selected="true"] {
    background-color: var(--bg-hover) !important;
    color: #ffffff !important;
}

/* ── number input ── */
.stNumberInput [data-baseweb="input"] {
    background-color: var(--bg-elevated) !important;
    border: 1px solid var(--border-subtle) !important;
    border-radius: 12px !important;
    min-height: 48px !important;
    transition: border-color 0.15s ease, box-shadow 0.15s ease !important;
}
.stNumberInput [data-baseweb="input"]:hover {
    border-color: #3b4a6b !important;
}
.stNumberInput [data-baseweb="input"]:focus-within {
    border-color: var(--border-focus) !important;
    box-shadow: 0 0 0 3px var(--accent-glow) !important;
}
.stNumberInput input {
    background-color: transparent !important;
    border: none !important;
    color: var(--text-primary) !important;
    font-size: 1rem !important;
    font-variant-numeric: tabular-nums !important;
    padding: 0 0.9rem !important;
}
.stNumberInput button {
    background: var(--bg-hover) !important;
    border: none !important;
    color: var(--text-primary) !important;
    border-radius: 8px !important;
    margin: 4px 3px !important;
    transition: background-color 0.15s ease !important;
}
.stNumberInput button:hover {
    background: #313f60 !important;
}

/* ── predict button ── */
.stButton > button,
[data-testid="stFormSubmitButton"] > button {
    width: 100% !important;
    background: linear-gradient(135deg, #f97316, #ea580c) !important;
    color: #ffffff !important;
    font-family: 'Syne', sans-serif !important;
    font-weight: 700 !important;
    font-size: 1.02rem !important;
    border: 1px solid rgba(255, 255, 255, 0.12) !important;
    border-radius: 12px !important;
    padding: 0.85rem 1.25rem !important;
    min-height: 52px !important;
    letter-spacing: 0.03em !important;
    margin-top: 0.75rem !important;
    transition: background 0.18s ease, transform 0.12s ease, box-shadow 0.18s ease !important;
    box-shadow: 0 8px 22px -6px rgba(249, 115, 22, 0.45) !important;
    cursor: pointer !important;
}
.stButton > button:hover,
[data-testid="stFormSubmitButton"] > button:hover {
    background: linear-gradient(135deg, #fb923c, #f97316) !important;
    transform: translateY(-1px) !important;
    box-shadow: 0 12px 26px -6px rgba(249, 115, 22, 0.55) !important;
}
.stButton > button:active,
[data-testid="stFormSubmitButton"] > button:active {
    transform: translateY(0px) !important;
}
.stButton > button:focus-visible,
[data-testid="stFormSubmitButton"] > button:focus-visible {
    outline: 2px solid #ffffff !important;
    outline-offset: 2px !important;
}

/* ── result card ── */
@keyframes resultReveal {
    from {
        opacity: 0.85;
        transform: translateY(6px);
    }
    to {
        opacity: 1;
        transform: translateY(0);
    }
}
.result-card {
    background: linear-gradient(165deg, #161f33 0%, #101726 100%);
    border: 1px solid rgba(249, 115, 22, 0.45);
    border-radius: 18px;
    padding: clamp(1.35rem, 5vw, 2rem);
    text-align: center;
    margin-top: 1.5rem;
    box-shadow:
        inset 0 1px 0 rgba(255, 255, 255, 0.06),
        0 16px 40px -12px rgba(0, 0, 0, 0.65),
        0 8px 24px -8px rgba(249, 115, 22, 0.14);
    animation: resultReveal 0.35s cubic-bezier(0.16, 1, 0.3, 1) both;
}
.result-label {
    font-size: 0.78rem;
    font-weight: 600;
    color: var(--text-on-card-muted);
    letter-spacing: 0.14em;
    text-transform: uppercase;
    margin-bottom: 0.5rem;
}
.result-price {
    font-family: 'Syne', sans-serif;
    font-size: clamp(2.25rem, 8.5vw, 3.4rem);
    font-weight: 800;
    color: var(--accent);
    line-height: 1.05;
    letter-spacing: -0.02em;
    font-variant-numeric: tabular-nums;
    margin-bottom: 0.5rem;
}
.result-sub {
    font-size: clamp(0.84rem, 2.5vw, 0.94rem);
    color: #cbd5e1;
    margin-bottom: 1.35rem;
    word-break: break-word;
    font-variant-numeric: tabular-nums;
}
.stats-grid {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 0.75rem;
}
.stat-box {
    background: var(--bg-elevated);
    border: 1px solid var(--border-subtle);
    border-radius: 12px;
    padding: 0.85rem 0.6rem;
}
.stat-val {
    font-family: 'Syne', sans-serif;
    font-size: clamp(1rem, 3.5vw, 1.22rem);
    font-weight: 700;
    color: #f8fafc;
    font-variant-numeric: tabular-nums;
}
.stat-lbl {
    font-size: clamp(0.7rem, 2vw, 0.76rem);
    color: var(--text-on-card-muted);
    margin-top: 4px;
    letter-spacing: 0.02em;
}

/* ── alerts ── */
.stAlert {
    background: var(--bg-elevated) !important;
    border-radius: 12px !important;
    margin-top: 1rem !important;
}

/* ── divider & footer ── */
.app-divider {
    border: none;
    border-top: 1px solid var(--border-subtle);
    margin: 2rem 0 1rem 0;
}
.app-footer {
    text-align: center;
    color: var(--text-secondary);
    font-size: 0.8rem;
    line-height: 1.5;
    margin: 0;
}

/* ── responsive & reduced motion ── */
@media screen and (max-width: 520px) {
    .block-container {
        padding: 1.25rem 0.9rem 2rem 0.9rem !important;
    }
    [data-testid="stForm"] {
        padding: 1.1rem 1rem 1.2rem 1rem !important;
    }
    [data-testid="column"] {
        min-width: 100% !important;
        flex: 1 1 100% !important;
    }
    .stats-grid {
        gap: 0.5rem;
    }
}
@media (prefers-reduced-motion: reduce) {
    .result-card {
        animation: none !important;
    }
    .stButton > button,
    [data-testid="stFormSubmitButton"] > button {
        transition: none !important;
    }
}
</style>
""", unsafe_allow_html=True)


# ── Load model ────────────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)
    with open(COLUMNS_PATH, "r") as f:
        data = json.load(f)
    columns = data if isinstance(data, list) else data["data_columns"]

    # Trust the model's own feature names when it exposes them; this is the
    # contract the trees were actually trained on. columns.json is only a
    # fallback for estimators that do not store feature names.
    booster = model.get_booster() if hasattr(model, "get_booster") else None
    feature_names = getattr(booster, "feature_names", None) or columns

    if len(feature_names) != len(columns) or set(feature_names) != set(columns):
        raise ValueError(
            "The model and columns.json describe different feature sets. "
            "Re-export the model and columns together from training."
        )
    if hasattr(model, "n_features_in_") and model.n_features_in_ != len(feature_names):
        raise ValueError(
            f"Model expects {model.n_features_in_} features but "
            f"{len(feature_names)} were found."
        )

    locations = sorted(
        [c.replace("location_", "") for c in columns if c.startswith("location_")]
    )
    return model, columns, feature_names, locations


try:
    model, columns, feature_names, locations = load_model()
except Exception as exc:
    st.error(
        "The price model could not be loaded. This usually means the pickle was "
        "saved with a different XGBoost version than the one installed.\n\n"
        f"**Details:** `{exc}`\n\n"
        "Re-export the model with the installed XGBoost version, or install the "
        "version pinned in `requirements.txt`."
    )
    st.stop()


# ── Predict ───────────────────────────────────────────────────────────────────
def predict_price(location, sqft, bath, balcony, bhk):
    row = dict.fromkeys(columns, 0.0)
    row["total_sqft"] = float(sqft)
    row["bath"] = float(bath)
    row["balcony"] = float(balcony)
    row["bhk"] = float(bhk)

    loc_col = f"location_{location}"
    if loc_col in row:
        row[loc_col] = 1.0

    # Build the input in the model's own feature order, never in the order of
    # a hand-built array. This prevents silent column-shift predictions.
    features = pd.DataFrame(
        [[row[name] for name in feature_names]], columns=feature_names
    )
    return round(float(model.predict(features)[0]), 2)


# ── Hero ──────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero-wrap">
    <div class="hero-mark" aria-hidden="true">
        <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="#f97316" stroke-width="1.85" stroke-linecap="round" stroke-linejoin="round">
            <path d="M3 10.5L12 3l9 7.5" />
            <path d="M5.5 9.5V20a1 1 0 0 0 1 1h11a1 1 0 0 0 1-1V9.5" />
            <path d="M9.5 21v-6.5a1 1 0 0 1 1-1h3a1 1 0 0 1 1 1V21" />
        </svg>
    </div>
    <h1 class="hero-title">Bengaluru <span>House Price</span> Predictor</h1>
    <p class="hero-sub">5,600+ listings &nbsp;·&nbsp; 254 locations &nbsp;·&nbsp; XGBoost</p>
</div>
""", unsafe_allow_html=True)


# ── Inputs ────────────────────────────────────────────────────────────────────
with st.form("prediction_form", border=False):
    location = st.selectbox(
        "Location",
        ["Select a location..."] + locations,
        help="Choose one of the 254 Bengaluru localities from the dataset.",
    )

    sqft = st.number_input(
        "Total Sqft",
        min_value=300,
        max_value=10000,
        value=1200,
        step=50,
        help="Built-up area in square feet (300 to 10,000).",
    )

    col1, col2, col3 = st.columns(3)
    with col1:
        bhk = st.selectbox("BHK", [1, 2, 3, 4, 5, 6], index=1)
    with col2:
        bath = st.selectbox("Bathrooms", [1, 2, 3, 4, 5, 6], index=1)
    with col3:
        balcony = st.selectbox("Balconies", [0, 1, 2, 3], index=1)

    predict_btn = st.form_submit_button("Predict Price", use_container_width=True)


# ── Result ────────────────────────────────────────────────────────────────────
if predict_btn:
    if location == "Select a location...":
        st.warning("Select a Bengaluru location above to calculate an estimate.")
    else:
        price = predict_price(location, sqft, bath, balcony, bhk)
        if price <= 0:
            st.warning(
                "This combination falls outside the model's reliable range "
                "(resulting in a non-positive estimate). Try increasing Total Sqft or reducing BHK."
            )
        else:
            ppsf = round((price * 100000) / sqft)
            st.markdown(f"""
            <div class="result-card" role="region" aria-label="Estimated property price">
                <div class="result-label">Estimated Price</div>
                <div class="result-price">₹{price:.2f} L</div>
                <div class="result-sub">{location} &nbsp;·&nbsp; {bhk} BHK &nbsp;·&nbsp; {sqft:,} sqft</div>
                <div class="stats-grid">
                    <div class="stat-box">
                        <div class="stat-val">₹{ppsf:,}</div>
                        <div class="stat-lbl">per sqft</div>
                    </div>
                    <div class="stat-box">
                        <div class="stat-val">{bath}</div>
                        <div class="stat-lbl">bathrooms</div>
                    </div>
                    <div class="stat-box">
                        <div class="stat-val">{balcony}</div>
                        <div class="stat-lbl">balconies</div>
                    </div>
                </div>
            </div>
            """, unsafe_allow_html=True)

            if sqft / bhk < 250 or bath > bhk + 2:
                st.info(
                    "Note: This area-to-room ratio is unusual in the training data, "
                    "so the estimate may be less representative."
                )

st.markdown("""
<hr class="app-divider" />
<p class="app-footer">
    Built by Shashank &nbsp;·&nbsp; Bengaluru Housing Dataset
</p>
""", unsafe_allow_html=True)
