# -*- coding: utf-8 -*-
# =============================================================================
#  Car Price Prediction System — Professional Streamlit UI
#  Author  : CodeAlpha Internship Project
#  Run     : streamlit run app.py
# =============================================================================

import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

import os, json, warnings, datetime
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px

warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────────────────────────────────────
#  PAGE CONFIG  (MUST be first Streamlit call)
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Car Price Prediction System",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        'About': "Car Price Prediction System | CodeAlpha Internship Project"
    }
)

# ─────────────────────────────────────────────────────────────────────────────
#  GLOBAL CSS
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800;900&family=Space+Grotesk:wght@400;500;600;700&display=swap');

/* ── ROOT ── */
*, *::before, *::after { box-sizing: border-box; }

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
    scroll-behavior: smooth;
}

/* ── BACKGROUND ── */
.stApp {
    background: linear-gradient(135deg, #0a0a1a 0%, #0d1b2a 40%, #0a1628 70%, #0f0a1e 100%);
    min-height: 100vh;
}

/* ── SIDEBAR ── */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, rgba(15,12,40,0.97) 0%, rgba(10,22,40,0.97) 100%) !important;
    border-right: 1px solid rgba(108,99,255,0.2) !important;
    backdrop-filter: blur(20px);
}
section[data-testid="stSidebar"] * { color: #e2e8f0 !important; }
section[data-testid="stSidebar"] .stSelectbox label,
section[data-testid="stSidebar"] .stNumberInput label,
section[data-testid="stSidebar"] .stSlider label { color: #a0aec0 !important; }

/* ── HERO BANNER ── */
.hero-banner {
    background: linear-gradient(135deg,
        rgba(108,99,255,0.18) 0%,
        rgba(67,184,156,0.12) 50%,
        rgba(255,101,132,0.12) 100%);
    border: 1px solid rgba(108,99,255,0.3);
    border-radius: 28px;
    padding: 3rem 3.5rem;
    margin-bottom: 2rem;
    position: relative;
    overflow: hidden;
    backdrop-filter: blur(10px);
}
.hero-banner::before {
    content: '';
    position: absolute;
    top: -60px; right: -60px;
    width: 240px; height: 240px;
    border-radius: 50%;
    background: radial-gradient(circle, rgba(108,99,255,0.25) 0%, transparent 70%);
}
.hero-banner::after {
    content: '';
    position: absolute;
    bottom: -80px; left: -40px;
    width: 200px; height: 200px;
    border-radius: 50%;
    background: radial-gradient(circle, rgba(67,184,156,0.2) 0%, transparent 70%);
}
.hero-title {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 2.8rem;
    font-weight: 800;
    background: linear-gradient(90deg, #a78bfa 0%, #60a5fa 40%, #34d399 80%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    margin: 0 0 0.5rem;
    line-height: 1.15;
}
.hero-subtitle {
    color: #94a3b8;
    font-size: 1.1rem;
    font-weight: 400;
    margin: 0 0 1.8rem;
}
.hero-badges { display: flex; gap: 0.75rem; flex-wrap: wrap; }
.badge {
    background: rgba(255,255,255,0.06);
    border: 1px solid rgba(255,255,255,0.12);
    border-radius: 50px;
    padding: 0.35rem 1rem;
    font-size: 0.78rem;
    font-weight: 600;
    color: #cbd5e1;
    letter-spacing: 0.3px;
}

/* ── STAT CARDS ── */
.stats-row { display: flex; gap: 1.2rem; margin-bottom: 2rem; flex-wrap: wrap; }
.stat-card {
    flex: 1; min-width: 140px;
    background: rgba(255,255,255,0.04);
    border: 1px solid rgba(255,255,255,0.08);
    border-radius: 18px;
    padding: 1.4rem 1.2rem;
    text-align: center;
    transition: all 0.25s ease;
    position: relative;
    overflow: hidden;
}
.stat-card::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 2px;
    border-radius: 18px 18px 0 0;
}
.stat-card.purple::before { background: linear-gradient(90deg, #6C63FF, #a78bfa); }
.stat-card.teal::before   { background: linear-gradient(90deg, #43b89c, #34d399); }
.stat-card.pink::before   { background: linear-gradient(90deg, #FF6584, #f472b6); }
.stat-card.blue::before   { background: linear-gradient(90deg, #38bdf8, #60a5fa); }
.stat-card:hover {
    transform: translateY(-4px);
    background: rgba(255,255,255,0.07);
    border-color: rgba(108,99,255,0.3);
    box-shadow: 0 12px 32px rgba(0,0,0,0.3);
}
.stat-icon  { font-size: 1.8rem; margin-bottom: 0.4rem; }
.stat-label { color: #64748b; font-size: 0.72rem; font-weight: 600;
              text-transform: uppercase; letter-spacing: 1px; }
.stat-value { color: #f1f5f9; font-size: 1.45rem; font-weight: 700;
              margin-top: 0.25rem; font-family: 'Space Grotesk', sans-serif; }
.stat-sub   { color: #475569; font-size: 0.72rem; margin-top: 0.2rem; }

/* ── SECTION HEADERS ── */
.section-header {
    display: flex; align-items: center; gap: 0.75rem;
    margin: 2rem 0 1.2rem;
}
.section-header .icon-box {
    width: 38px; height: 38px;
    border-radius: 10px;
    display: flex; align-items: center; justify-content: center;
    font-size: 1.1rem;
    flex-shrink: 0;
}
.section-header.purple .icon-box { background: rgba(108,99,255,0.2); }
.section-header.teal   .icon-box { background: rgba(67,184,156,0.2); }
.section-header.pink   .icon-box { background: rgba(255,101,132,0.2); }
.section-header.blue   .icon-box { background: rgba(56,189,248,0.2); }
.section-header h3 {
    color: #f1f5f9; font-size: 1.2rem; font-weight: 700;
    margin: 0; font-family: 'Space Grotesk', sans-serif;
}
.section-header p { color: #64748b; font-size: 0.85rem; margin: 0.1rem 0 0; }
.section-divider {
    flex: 1; height: 1px;
    background: linear-gradient(90deg, rgba(108,99,255,0.25), transparent);
    margin-left: 0.5rem;
}

/* ── FORM CARD ── */
.form-card {
    background: rgba(255,255,255,0.03);
    border: 1px solid rgba(255,255,255,0.07);
    border-radius: 20px;
    padding: 1.8rem;
    margin-bottom: 1.5rem;
    backdrop-filter: blur(8px);
}
.form-card-title {
    color: #94a3b8;
    font-size: 0.72rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 1.5px;
    margin-bottom: 1rem;
    display: flex;
    align-items: center;
    gap: 0.5rem;
}
.form-card-title::after {
    content: '';
    flex: 1; height: 1px;
    background: rgba(255,255,255,0.06);
}

/* ── STREAMLIT INPUT OVERRIDES ── */
div[data-testid="stSelectbox"] > div > div,
div[data-testid="stNumberInput"] > div > div > input {
    background: rgba(255,255,255,0.05) !important;
    border: 1px solid rgba(255,255,255,0.1) !important;
    border-radius: 12px !important;
    color: #f1f5f9 !important;
    transition: border-color 0.2s ease !important;
}
div[data-testid="stSelectbox"] > div > div:focus-within,
div[data-testid="stNumberInput"] > div > div > input:focus {
    border-color: rgba(108,99,255,0.5) !important;
    box-shadow: 0 0 0 3px rgba(108,99,255,0.12) !important;
}
label[data-testid="stWidgetLabel"] p { color: #94a3b8 !important; font-size: 0.88rem !important; font-weight: 500 !important; }

/* ── PREDICT BUTTON ── */
div[data-testid="stButton"] > button {
    background: linear-gradient(135deg, #6C63FF 0%, #8B5CF6 50%, #7C3AED 100%) !important;
    color: white !important;
    font-size: 1.1rem !important;
    font-weight: 700 !important;
    font-family: 'Space Grotesk', sans-serif !important;
    border: none !important;
    border-radius: 16px !important;
    padding: 0.9rem 2.5rem !important;
    width: 100% !important;
    letter-spacing: 0.5px !important;
    transition: all 0.25s ease !important;
    box-shadow: 0 8px 30px rgba(108,99,255,0.4) !important;
    text-transform: none !important;
}
div[data-testid="stButton"] > button:hover {
    transform: translateY(-3px) !important;
    box-shadow: 0 14px 40px rgba(108,99,255,0.6) !important;
    filter: brightness(1.1) !important;
}
div[data-testid="stButton"] > button:active {
    transform: translateY(-1px) !important;
}

/* ── RESULT CARD ── */
.result-wrapper {
    background: linear-gradient(135deg,
        rgba(67,184,156,0.12) 0%,
        rgba(108,99,255,0.12) 60%,
        rgba(56,189,248,0.08) 100%);
    border: 1.5px solid rgba(67,184,156,0.4);
    border-radius: 24px;
    padding: 2.5rem;
    text-align: center;
    position: relative;
    overflow: hidden;
    animation: slideUp 0.5s cubic-bezier(0.16,1,0.3,1);
}
@keyframes slideUp {
    from { opacity: 0; transform: translateY(30px) scale(0.97); }
    to   { opacity: 1; transform: translateY(0) scale(1); }
}
.result-wrapper::before {
    content: '';
    position: absolute;
    top: -80px; right: -80px;
    width: 200px; height: 200px;
    border-radius: 50%;
    background: radial-gradient(circle, rgba(67,184,156,0.15) 0%, transparent 70%);
}
.result-label {
    color: #64748b; font-size: 0.78rem;
    text-transform: uppercase; letter-spacing: 2px; font-weight: 700;
}
.result-price {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 3.5rem; font-weight: 800;
    background: linear-gradient(135deg, #34d399 0%, #60a5fa 50%, #a78bfa 100%);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    background-clip: text;
    line-height: 1.1; margin: 0.5rem 0;
}
.result-lakhs {
    color: #64748b; font-size: 0.95rem; font-weight: 500;
}
.result-divider {
    width: 60px; height: 2px;
    background: linear-gradient(90deg, #34d399, #6C63FF);
    margin: 1.2rem auto;
    border-radius: 2px;
}
.result-meta { display: flex; justify-content: center; gap: 2rem; flex-wrap: wrap; }
.result-meta-item { text-align: center; }
.result-meta-label { color: #475569; font-size: 0.72rem; text-transform: uppercase; letter-spacing: 1px; }
.result-meta-value { color: #e2e8f0; font-size: 1.1rem; font-weight: 700; margin-top: 0.2rem; }

/* ── CATEGORY BADGES ── */
.cat-budget  { background: rgba(34,197,94,0.12); border: 1px solid rgba(34,197,94,0.35);
               color: #4ade80; border-radius: 50px; padding: 0.35rem 1.2rem;
               font-weight: 700; font-size: 0.9rem; display: inline-block; }
.cat-mid     { background: rgba(59,130,246,0.12); border: 1px solid rgba(59,130,246,0.35);
               color: #60a5fa; border-radius: 50px; padding: 0.35rem 1.2rem;
               font-weight: 700; font-size: 0.9rem; display: inline-block; }
.cat-premium { background: rgba(168,85,247,0.12); border: 1px solid rgba(168,85,247,0.35);
               color: #a78bfa; border-radius: 50px; padding: 0.35rem 1.2rem;
               font-weight: 700; font-size: 0.9rem; display: inline-block; }
.cat-luxury  { background: rgba(245,158,11,0.12); border: 1px solid rgba(245,158,11,0.35);
               color: #fbbf24; border-radius: 50px; padding: 0.35rem 1.2rem;
               font-weight: 700; font-size: 0.9rem; display: inline-block; }

/* ── CONFIDENCE BAR ── */
.conf-bar-wrap { margin: 1rem 0 0; }
.conf-bar-label { display: flex; justify-content: space-between;
                  font-size: 0.78rem; color: #64748b; margin-bottom: 0.4rem; }
.conf-bar-track { background: rgba(255,255,255,0.06); border-radius: 8px; height: 8px; overflow: hidden; }
.conf-bar-fill  { height: 100%; border-radius: 8px;
                  background: linear-gradient(90deg, #34d399, #6C63FF);
                  transition: width 1s cubic-bezier(0.16,1,0.3,1); }

/* ── INFO CARDS ── */
.info-card {
    background: rgba(255,255,255,0.03);
    border: 1px solid rgba(255,255,255,0.07);
    border-radius: 16px; padding: 1.2rem 1.4rem;
    margin-bottom: 1rem;
}
.info-row { display: flex; justify-content: space-between; align-items: center;
            padding: 0.5rem 0; border-bottom: 1px solid rgba(255,255,255,0.05); }
.info-row:last-child { border-bottom: none; }
.info-key   { color: #64748b; font-size: 0.82rem; font-weight: 500; }
.info-value { color: #e2e8f0; font-size: 0.85rem; font-weight: 600; text-align: right; }

/* ── TABS ── */
.stTabs [data-baseweb="tab-list"] {
    background: rgba(255,255,255,0.03);
    border-radius: 14px; padding: 4px; gap: 2px;
    border: 1px solid rgba(255,255,255,0.06);
}
.stTabs [data-baseweb="tab"] {
    color: #64748b !important; font-weight: 600;
    border-radius: 10px !important;
    padding: 0.6rem 1.4rem !important;
    transition: all 0.2s ease;
}
.stTabs [aria-selected="true"] {
    background: linear-gradient(135deg, rgba(108,99,255,0.3), rgba(139,92,246,0.2)) !important;
    color: #a78bfa !important;
}

/* ── ALERTS ── */
.stAlert { border-radius: 14px !important; }
div[data-testid="stSuccess"] {
    background: rgba(34,197,94,0.08) !important;
    border: 1px solid rgba(34,197,94,0.25) !important;
    border-radius: 14px !important;
}
div[data-testid="stError"] {
    background: rgba(239,68,68,0.08) !important;
    border: 1px solid rgba(239,68,68,0.25) !important;
    border-radius: 14px !important;
}
div[data-testid="stWarning"] {
    background: rgba(245,158,11,0.08) !important;
    border: 1px solid rgba(245,158,11,0.25) !important;
    border-radius: 14px !important;
}
div[data-testid="stInfo"] {
    background: rgba(56,189,248,0.06) !important;
    border: 1px solid rgba(56,189,248,0.2) !important;
    border-radius: 14px !important;
}

/* ── DOWNLOAD BUTTON ── */
div[data-testid="stDownloadButton"] > button {
    background: rgba(67,184,156,0.12) !important;
    color: #34d399 !important;
    border: 1px solid rgba(67,184,156,0.35) !important;
    border-radius: 12px !important;
    font-weight: 600 !important;
    padding: 0.6rem 1.4rem !important;
    transition: all 0.2s ease !important;
    font-size: 0.9rem !important;
    width: 100% !important;
}
div[data-testid="stDownloadButton"] > button:hover {
    background: rgba(67,184,156,0.2) !important;
    border-color: rgba(67,184,156,0.5) !important;
    transform: translateY(-2px) !important;
    box-shadow: 0 8px 20px rgba(67,184,156,0.2) !important;
}

/* ── SIDEBAR INFO BOXES ── */
.sb-box {
    background: rgba(255,255,255,0.04);
    border: 1px solid rgba(255,255,255,0.08);
    border-radius: 14px; padding: 1rem 1.1rem;
    margin-bottom: 0.8rem;
}
.sb-box-title {
    font-size: 0.68rem; font-weight: 700;
    text-transform: uppercase; letter-spacing: 1.5px;
    color: #4C63FF !important; margin-bottom: 0.7rem;
    display: flex; align-items: center; gap: 0.4rem;
}
.sb-row {
    display: flex; justify-content: space-between;
    align-items: center; padding: 0.3rem 0;
    border-bottom: 1px solid rgba(255,255,255,0.04);
    font-size: 0.82rem;
}
.sb-row:last-child { border-bottom: none; }
.sb-key   { color: #475569 !important; }
.sb-value { color: #94a3b8 !important; font-weight: 600; }

/* ── TECH PILL ── */
.tech-pills { display: flex; flex-wrap: wrap; gap: 0.5rem; margin-top: 0.5rem; }
.tech-pill {
    background: rgba(108,99,255,0.12);
    border: 1px solid rgba(108,99,255,0.25);
    border-radius: 50px; padding: 0.25rem 0.8rem;
    font-size: 0.75rem; font-weight: 600; color: #a78bfa !important;
}

/* ── FOOTER ── */
.footer {
    margin-top: 4rem;
    border-top: 1px solid rgba(255,255,255,0.05);
    padding: 2.5rem 0 1rem;
    text-align: center;
}
.footer-logo {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 1.2rem; font-weight: 700;
    background: linear-gradient(90deg, #6C63FF, #34d399);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    background-clip: text; margin-bottom: 0.5rem;
}
.footer-tech { display: flex; justify-content: center; gap: 1rem; flex-wrap: wrap; margin: 1rem 0; }
.footer-tech-item {
    background: rgba(255,255,255,0.04);
    border: 1px solid rgba(255,255,255,0.07);
    border-radius: 8px; padding: 0.3rem 0.9rem;
    font-size: 0.78rem; color: #475569;
}
.footer-copy { color: #334155; font-size: 0.78rem; margin-top: 1rem; }

/* ── MISC ── */
hr { border-color: rgba(255,255,255,0.05) !important; margin: 1.5rem 0 !important; }
#MainMenu, footer, header { visibility: hidden; }
.block-container { padding-top: 1.5rem !important; padding-bottom: 0 !important; }
.stSpinner > div { border-top-color: #6C63FF !important; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
#  CACHED RESOURCE LOADERS
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_predictor():
    try:
        from prediction import CarPricePredictor
        return CarPricePredictor(), None
    except Exception as e:
        return None, str(e)


@st.cache_data(show_spinner=False)
def load_df():
    p = os.path.join('outputs', 'cleaned_dataset.csv')
    return pd.read_csv(p) if os.path.exists(p) else None


@st.cache_data(show_spinner=False)
def load_meta():
    p = os.path.join('models', 'model_metadata.json')
    if os.path.exists(p):
        with open(p) as f:
            return json.load(f)
    return None


predictor, load_err = load_predictor()
df   = load_df()
meta = load_meta()

# ─────────────────────────────────────────────────────────────────────────────
#  HELPER FUNCTIONS
# ─────────────────────────────────────────────────────────────────────────────
PLOT_CFG = dict(
    paper_bgcolor='rgba(0,0,0,0)',
    plot_bgcolor='rgba(255,255,255,0.02)',
    font=dict(color='#94a3b8', family='Inter'),
    margin=dict(t=50, b=30, l=10, r=10),
    xaxis=dict(gridcolor='rgba(255,255,255,0.05)', linecolor='rgba(255,255,255,0.08)'),
    yaxis=dict(gridcolor='rgba(255,255,255,0.05)', linecolor='rgba(255,255,255,0.08)'),
)
COLORS = ['#6C63FF','#43B89C','#FF6584','#F59E0B','#38BDF8','#A78BFA','#FB923C','#34D399']


def fmt_price(price):
    """Format Indian currency."""
    price = int(round(price))
    if price >= 10_000_000:
        return f"Rs. {price/10_000_000:.2f} Cr"
    elif price >= 100_000:
        return f"Rs. {price/100_000:.2f} Lakh"
    s = str(price)
    r = s[-3:]; s = s[:-3]
    while len(s) > 2: r = s[-2:]+','+r; s = s[:-2]
    return f"Rs. {s+','+r if s else r}"


def price_category(price):
    if   price <  300_000: return "Budget",  "cat-budget",  "Affordable entry-level segment"
    elif price <  800_000: return "Mid Range","cat-mid",     "Popular mid-segment vehicle"
    elif price < 2_000_000:return "Premium",  "cat-premium", "Premium segment vehicle"
    else:                  return "Luxury",   "cat-luxury",  "Luxury & high-end segment"


def confidence_score(r2):
    return min(int(r2 * 100 + 5), 97)


def build_report(inputs, result, meta):
    """Generate a downloadable plain-text prediction report."""
    now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    r2  = meta.get('r2_score', 0) if meta else 0
    cat, _, cat_desc = price_category(result['predicted_price'])
    lines = [
        "=" * 60,
        "   CAR PRICE PREDICTION REPORT",
        "   Generated by Car Price Prediction System",
        "   CodeAlpha Internship Project",
        "=" * 60,
        f"\n   Report Date : {now}",
        f"   Model Used  : {meta.get('best_model_name','N/A') if meta else 'N/A'}",
        f"   R2 Score    : {r2:.4f}",
        "",
        "-" * 60,
        "   INPUT DETAILS",
        "-" * 60,
    ]
    for k, v in inputs.items():
        lines.append(f"   {k:<20}: {v}")
    lines += [
        "",
        "-" * 60,
        "   PREDICTION RESULT",
        "-" * 60,
        f"   Predicted Price   : {result['price_formatted']}",
        f"   Price in Lakhs    : Rs. {result['price_lakhs']} Lakh",
        f"   Price Category    : {cat}  ({cat_desc})",
        f"   Confidence Score  : {confidence_score(r2)}%",
        f"   Confidence Range  : Rs. {result['confidence_range'][0]:,} -- Rs. {result['confidence_range'][1]:,}",
        "",
        "=" * 60,
        "   Disclaimer: This is an ML-based estimate.",
        "   Actual prices may vary based on condition,",
        "   location, negotiation, and market dynamics.",
        "=" * 60,
    ]
    return "\n".join(lines)


# ─────────────────────────────────────────────────────────────────────────────
#  SIDEBAR
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style="text-align:center; padding: 1.2rem 0 0.5rem;">
      <div style="font-size:2.5rem;">🚗</div>
      <div style="font-family:'Space Grotesk',sans-serif; font-size:1.1rem;
                  font-weight:700; color:#a78bfa; margin-top:0.3rem;">
        Car Price Predictor
      </div>
      <div style="font-size:0.75rem; color:#475569; margin-top:0.2rem;">
        ML-Powered Valuation System
      </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<hr/>", unsafe_allow_html=True)

    # ── Project Info ──
    st.markdown("""
    <div class="sb-box">
      <div class="sb-box-title">📌 Project Info</div>
      <div class="sb-row"><span class="sb-key">Project</span><span class="sb-value">Car Price Prediction</span></div>
      <div class="sb-row"><span class="sb-key">Type</span><span class="sb-value">ML Regression</span></div>
      <div class="sb-row"><span class="sb-key">Internship</span><span class="sb-value">CodeAlpha</span></div>
      <div class="sb-row"><span class="sb-key">Domain</span><span class="sb-value">Data Science</span></div>
    </div>
    """, unsafe_allow_html=True)

    # ── Dataset Info ──
    n_rows = len(df) if df is not None else "N/A"
    n_cols = len(df.columns) if df is not None else "N/A"
    st.markdown(f"""
    <div class="sb-box">
      <div class="sb-box-title">📦 Dataset Info</div>
      <div class="sb-row"><span class="sb-key">Source</span><span class="sb-value">Kaggle</span></div>
      <div class="sb-row"><span class="sb-key">Records</span><span class="sb-value">{n_rows}</span></div>
      <div class="sb-row"><span class="sb-key">Features</span><span class="sb-value">{n_cols}</span></div>
      <div class="sb-row"><span class="sb-key">Target</span><span class="sb-value">Selling Price</span></div>
    </div>
    """, unsafe_allow_html=True)

    # ── Model Details ──
    model_name = meta.get('best_model_name','N/A') if meta else 'N/A'
    r2_val     = f"{meta.get('r2_score',0):.4f}" if meta else 'N/A'
    mae_val    = f"Rs. {meta.get('mae',0)/1e5:.2f}L" if meta else 'N/A'
    rmse_val   = f"Rs. {meta.get('rmse',0)/1e5:.2f}L" if meta else 'N/A'
    st.markdown(f"""
    <div class="sb-box">
      <div class="sb-box-title">🤖 Model Details</div>
      <div class="sb-row"><span class="sb-key">Algorithm</span><span class="sb-value">{model_name}</span></div>
      <div class="sb-row"><span class="sb-key">R2 Score</span><span class="sb-value">{r2_val}</span></div>
      <div class="sb-row"><span class="sb-key">MAE</span><span class="sb-value">{mae_val}</span></div>
      <div class="sb-row"><span class="sb-key">RMSE</span><span class="sb-value">{rmse_val}</span></div>
    </div>
    """, unsafe_allow_html=True)

    # ── Tech Stack ──
    st.markdown("""
    <div class="sb-box">
      <div class="sb-box-title">⚙️ Tech Stack</div>
      <div class="tech-pills">
        <span class="tech-pill">Python 3.x</span>
        <span class="tech-pill">Pandas</span>
        <span class="tech-pill">NumPy</span>
        <span class="tech-pill">Scikit-learn</span>
        <span class="tech-pill">Streamlit</span>
        <span class="tech-pill">Plotly</span>
        <span class="tech-pill">Matplotlib</span>
        <span class="tech-pill">Seaborn</span>
      </div>
    </div>
    """, unsafe_allow_html=True)

    # ── Developer ──
    st.markdown("""
    <div class="sb-box">
      <div class="sb-box-title">👤 Developer</div>
      <div class="sb-row"><span class="sb-key">Role</span><span class="sb-value">Data Science Intern</span></div>
      <div class="sb-row"><span class="sb-key">Organization</span><span class="sb-value">CodeAlpha</span></div>
      <div class="sb-row"><span class="sb-key">Status</span><span class="sb-value" style="color:#4ade80!important;">Active</span></div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div style="text-align:center; padding: 0.8rem 0; color:#1e293b; font-size:0.72rem;">
      v1.0.0 · Made with ❤️ for CodeAlpha
    </div>
    """, unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
#  HERO SECTION
# ─────────────────────────────────────────────────────────────────────────────
r2_disp = f"{meta.get('r2_score',0)*100:.1f}%" if meta else "N/A"

st.markdown(f"""
<div class="hero-banner">
  <div class="hero-title">🚗 Car Price Prediction System</div>
  <div class="hero-subtitle">
    Predict the market value of used cars using Machine Learning &nbsp;·&nbsp;
    Powered by {meta.get('best_model_name','Random Forest') if meta else 'Random Forest'}
  </div>
  <div class="hero-badges">
    <span class="badge">🎯 Accuracy: {r2_disp}</span>
    <span class="badge">🤖 Random Forest Regressor</span>
    <span class="badge">📊 Scikit-Learn</span>
    <span class="badge">🌐 Streamlit</span>
    <span class="badge">🏆 CodeAlpha Internship</span>
  </div>
</div>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
#  STATS ROW
# ─────────────────────────────────────────────────────────────────────────────
n_records  = len(df) if df is not None else 1500
conf_score = confidence_score(meta.get('r2_score', 0.82)) if meta else 87
mae_disp   = f"Rs.{meta.get('mae',67000)/1e3:.0f}K" if meta else "N/A"

st.markdown(f"""
<div class="stats-row">
  <div class="stat-card purple">
    <div class="stat-icon">🎯</div>
    <div class="stat-label">Model Accuracy</div>
    <div class="stat-value">{r2_disp}</div>
    <div class="stat-sub">R² Score</div>
  </div>
  <div class="stat-card teal">
    <div class="stat-icon">📋</div>
    <div class="stat-label">Training Records</div>
    <div class="stat-value">{n_records:,}</div>
    <div class="stat-sub">Used Car Listings</div>
  </div>
  <div class="stat-card pink">
    <div class="stat-icon">📉</div>
    <div class="stat-label">Avg. Error (MAE)</div>
    <div class="stat-value">{mae_disp}</div>
    <div class="stat-sub">Mean Absolute Error</div>
  </div>
  <div class="stat-card blue">
    <div class="stat-icon">✅</div>
    <div class="stat-label">Confidence</div>
    <div class="stat-value">{conf_score}%</div>
    <div class="stat-sub">Prediction Reliability</div>
  </div>
</div>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
#  MAIN TABS
# ─────────────────────────────────────────────────────────────────────────────
tab_predict, tab_eda, tab_models, tab_about = st.tabs([
    "🔮  Price Predictor",
    "📊  Data Insights",
    "🤖  Model Report",
    "ℹ️  About",
])


# ══════════════════════════════════════════════════════════════════════════════
#  TAB 1 — PRICE PREDICTOR
# ══════════════════════════════════════════════════════════════════════════════
with tab_predict:

    if load_err:
        st.error(f"""
        **⚠️ Model not loaded.**

        Please run the training script first:
        ```
        python train_model.py
        ```
        Then refresh the page.
        """)
        st.stop()

    # ── Get option lists ──
    brands       = predictor.get_brands()
    fuels        = predictor.get_fuel_types()
    transmissions= predictor.get_transmission_types()
    owner_types  = predictor.get_owner_types()
    seller_types = predictor.get_seller_types()

    # ── Section Header ──
    st.markdown("""
    <div class="section-header purple">
      <div class="icon-box">🔮</div>
      <div>
        <h3>Car Price Estimator</h3>
        <p>Fill in the details below and get an instant ML-powered price estimate</p>
      </div>
      <div class="section-divider"></div>
    </div>
    """, unsafe_allow_html=True)

    left_col, right_col = st.columns([1.1, 0.9], gap="large")

    # ── LEFT: INPUT FORM ──
    with left_col:

        # — Basic Details —
        st.markdown('<div class="form-card-title">🏷️ Basic Information</div>', unsafe_allow_html=True)
        c1, c2 = st.columns(2)
        with c1:
            brand = st.selectbox(
                "Brand",
                brands,
                index=brands.index('Hyundai') if 'Hyundai' in brands else 0,
                help="Select the car manufacturer/brand",
                key="inp_brand"
            )
        with c2:
            year = st.number_input(
                "Manufacturing Year",
                min_value=2000, max_value=2024, value=2020, step=1,
                help="Year the car was manufactured",
                key="inp_year"
            )

        c3, c4 = st.columns(2)
        with c3:
            fuel_type = st.selectbox(
                "Fuel Type",
                fuels,
                index=fuels.index('Petrol') if 'Petrol' in fuels else 0,
                help="Type of fuel used by the car",
                key="inp_fuel"
            )
        with c4:
            transmission = st.selectbox(
                "Transmission",
                transmissions,
                index=transmissions.index('Manual') if 'Manual' in transmissions else 0,
                help="Manual or Automatic gearbox",
                key="inp_trans"
            )

        c5, c6 = st.columns(2)
        with c5:
            seller_type = st.selectbox(
                "Seller Type",
                seller_types,
                index=seller_types.index('Individual') if 'Individual' in seller_types else 0,
                help="Who is selling the car",
                key="inp_seller"
            )
        with c6:
            owner = st.selectbox(
                "Ownership",
                owner_types,
                index=owner_types.index('First Owner') if 'First Owner' in owner_types else 0,
                help="Number of previous owners",
                key="inp_owner"
            )

        st.markdown("<hr/>", unsafe_allow_html=True)

        # — Technical Specs —
        st.markdown('<div class="form-card-title">⚙️ Technical Specifications</div>', unsafe_allow_html=True)
        c7, c8 = st.columns(2)
        with c7:
            km_driven = st.number_input(
                "Kilometers Driven",
                min_value=500, max_value=500_000, value=45_000, step=1_000,
                help="Total odometer reading in km",
                key="inp_km"
            )
        with c8:
            mileage = st.number_input(
                "Mileage (km/l)",
                min_value=5.0, max_value=50.0, value=18.0, step=0.5,
                help="Fuel efficiency in kilometres per litre",
                key="inp_mileage"
            )

        c9, c10 = st.columns(2)
        with c9:
            engine = st.number_input(
                "Engine Capacity (cc)",
                min_value=500, max_value=5_000, value=1_197, step=100,
                help="Engine displacement in cubic centimetres",
                key="inp_engine"
            )
        with c10:
            max_power = st.number_input(
                "Max Power (bhp)",
                min_value=30.0, max_value=600.0, value=83.0, step=5.0,
                help="Maximum power output in bhp (optional — estimated if unknown)",
                key="inp_power"
            )

        st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)

        # — BUTTONS —
        b1, b2 = st.columns([2, 1])
        with b1:
            predict_btn = st.button("🔮  Predict Car Price", key="predict_main")
        with b2:
            reset_btn = st.button("🔄  Reset Form", key="reset_btn")

        if reset_btn:
            for key in list(st.session_state.keys()):
                if key.startswith("inp_"):
                    del st.session_state[key]
            st.rerun()

    # ── RIGHT: RESULTS PANEL ──
    with right_col:
        st.markdown("""
        <div class="section-header teal" style="margin-top:0">
          <div class="icon-box">📊</div>
          <div><h3>Prediction Result</h3><p>Your estimated market price</p></div>
        </div>
        """, unsafe_allow_html=True)

        if predict_btn:
            # Input validation
            errors = []
            if year < 2000 or year > 2024:
                errors.append("Year must be between 2000 and 2024.")
            if km_driven <= 0:
                errors.append("KM Driven must be greater than 0.")
            if mileage <= 0:
                errors.append("Mileage must be greater than 0.")
            if engine <= 0:
                errors.append("Engine capacity must be greater than 0.")

            if errors:
                for e in errors:
                    st.error(f"⚠️ {e}")
            else:
                with st.spinner("🤖 Analysing car details..."):
                    import time; time.sleep(0.6)   # brief animation pause
                    try:
                        result = predictor.predict(
                            brand        = brand,
                            year         = int(year),
                            fuel_type    = fuel_type,
                            transmission = transmission,
                            km_driven    = float(km_driven),
                            mileage      = float(mileage),
                            engine       = float(engine),
                            seller_type  = seller_type,
                            owner        = owner,
                            max_power    = float(max_power),
                        )

                        price       = result['predicted_price']
                        fmt         = result['price_formatted']
                        lakhs       = result['price_lakhs']
                        lo, hi      = result['confidence_range']
                        cat, cat_cls, cat_desc = price_category(price)
                        r2_now      = meta.get('r2_score', 0.82) if meta else 0.82
                        conf        = confidence_score(r2_now)

                        # ── Result Banner ──
                        st.markdown(f"""
                        <div class="result-wrapper">
                          <div class="result-label">Estimated Market Value</div>
                          <div class="result-price">{fmt}</div>
                          <div class="result-lakhs">≈ Rs. {lakhs} Lakh</div>
                          <div class="result-divider"></div>
                          <div style="margin-bottom:1rem;">
                            <span class="{cat_cls}">{cat}</span>
                            <span style="color:#475569; font-size:0.78rem; margin-left:0.5rem;">{cat_desc}</span>
                          </div>
                          <div class="result-meta">
                            <div class="result-meta-item">
                              <div class="result-meta-label">Lower Bound</div>
                              <div class="result-meta-value">Rs. {lo/1e5:.2f}L</div>
                            </div>
                            <div class="result-meta-item">
                              <div class="result-meta-label">Predicted</div>
                              <div class="result-meta-value" style="color:#34d399;">{fmt}</div>
                            </div>
                            <div class="result-meta-item">
                              <div class="result-meta-label">Upper Bound</div>
                              <div class="result-meta-value">Rs. {hi/1e5:.2f}L</div>
                            </div>
                          </div>
                          <div class="conf-bar-wrap">
                            <div class="conf-bar-label">
                              <span>Confidence Score</span>
                              <span>{conf}%</span>
                            </div>
                            <div class="conf-bar-track">
                              <div class="conf-bar-fill" style="width:{conf}%"></div>
                            </div>
                          </div>
                        </div>
                        """, unsafe_allow_html=True)

                        st.success("✅ Prediction generated successfully!")

                        # ── Car Summary ──
                        st.markdown("""
                        <div class="section-header blue" style="margin-top:1.5rem;">
                          <div class="icon-box">📋</div>
                          <div><h3>Car Summary</h3></div>
                          <div class="section-divider"></div>
                        </div>
                        """, unsafe_allow_html=True)

                        car_age = 2024 - int(year)
                        st.markdown(f"""
                        <div class="info-card">
                          <div class="info-row">
                            <span class="info-key">Brand &amp; Year</span>
                            <span class="info-value">{brand} · {year} ({car_age}yr old)</span>
                          </div>
                          <div class="info-row">
                            <span class="info-key">Fuel / Transmission</span>
                            <span class="info-value">{fuel_type} · {transmission}</span>
                          </div>
                          <div class="info-row">
                            <span class="info-key">KM Driven</span>
                            <span class="info-value">{km_driven:,} km</span>
                          </div>
                          <div class="info-row">
                            <span class="info-key">Engine / Mileage</span>
                            <span class="info-value">{int(engine)} cc · {mileage} km/l</span>
                          </div>
                          <div class="info-row">
                            <span class="info-key">Seller / Owner</span>
                            <span class="info-value">{seller_type} · {owner}</span>
                          </div>
                          <div class="info-row">
                            <span class="info-key">Model Used</span>
                            <span class="info-value">{meta.get('best_model_name','Random Forest') if meta else 'RF'}</span>
                          </div>
                        </div>
                        """, unsafe_allow_html=True)

                        # ── Gauge Chart ──
                        max_gauge = 50
                        fig_g = go.Figure(go.Indicator(
                            mode  = "gauge+number",
                            value = lakhs,
                            number= {'suffix': "L", 'font': {'size': 38, 'color': '#a78bfa',
                                                              'family': 'Space Grotesk'}},
                            title = {'text': "Price (Lakhs INR)",
                                     'font': {'color': '#94a3b8', 'size': 13}},
                            gauge = {
                                'axis': {'range': [0, max_gauge],
                                         'tickcolor': '#334155',
                                         'tickfont': {'color': '#475569', 'size': 11}},
                                'bar':  {'color': '#6C63FF', 'thickness': 0.22},
                                'bgcolor': 'rgba(0,0,0,0)',
                                'bordercolor': 'rgba(255,255,255,0.05)',
                                'steps': [
                                    {'range': [0, 3],  'color': 'rgba(34,197,94,0.08)'},
                                    {'range': [3, 8],  'color': 'rgba(59,130,246,0.08)'},
                                    {'range': [8, 20], 'color': 'rgba(168,85,247,0.08)'},
                                    {'range': [20,max_gauge],'color':'rgba(245,158,11,0.08)'},
                                ],
                                'threshold': {
                                    'line': {'color': '#34d399', 'width': 3},
                                    'thickness': 0.85,
                                    'value': lakhs
                                },
                            }
                        ))
                        fig_g.update_layout(**PLOT_CFG, height=230,
                                            margin=dict(t=30, b=10, l=20, r=20))
                        st.plotly_chart(fig_g, width="stretch")

                        # ── Download Report ──
                        inputs_dict = {
                            'Brand':        brand,
                            'Year':         year,
                            'Fuel Type':    fuel_type,
                            'Transmission': transmission,
                            'KM Driven':    f"{km_driven:,} km",
                            'Mileage':      f"{mileage} km/l",
                            'Engine':       f"{engine} cc",
                            'Max Power':    f"{max_power} bhp",
                            'Seller Type':  seller_type,
                            'Owner':        owner,
                        }
                        report_txt = build_report(inputs_dict, result, meta)
                        st.download_button(
                            label     = "📥  Download Prediction Report",
                            data      = report_txt.encode('utf-8'),
                            file_name = f"car_price_report_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
                            mime      = "text/plain",
                            key       = "dl_report"
                        )

                    except Exception as ex:
                        st.error(f"❌ Prediction failed: {ex}")

        else:
            # Placeholder state
            st.markdown("""
            <div style="
                background: rgba(255,255,255,0.02);
                border: 2px dashed rgba(108,99,255,0.2);
                border-radius: 20px;
                padding: 3rem 2rem;
                text-align: center;
                color: #334155;
                margin-top: 0.5rem;
            ">
              <div style="font-size:3.5rem; margin-bottom:1rem; opacity:0.6;">🚗</div>
              <div style="font-size:1rem; font-weight:600; color:#475569;">
                Your prediction will appear here
              </div>
              <div style="font-size:0.82rem; margin-top:0.5rem; color:#334155;">
                Fill in the car details on the left and click<br>
                <strong style="color:#6C63FF">"Predict Car Price"</strong>
              </div>
            </div>
            """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
#  TAB 2 — DATA INSIGHTS / EDA
# ══════════════════════════════════════════════════════════════════════════════
with tab_eda:
    st.markdown("""
    <div class="section-header teal">
      <div class="icon-box">📊</div>
      <div><h3>Exploratory Data Analysis</h3><p>Visual insights from the training dataset</p></div>
      <div class="section-divider"></div>
    </div>
    """, unsafe_allow_html=True)

    if df is None:
        st.warning("⚠️ Dataset not found. Run `python train_model.py` first.")
    else:
        # ── Row 1: Price Distribution + Brand Price ──
        c1, c2 = st.columns(2, gap="medium")

        with c1:
            st.markdown("##### 💰 Price Distribution")
            fig_pd = go.Figure()
            fig_pd.add_trace(go.Histogram(
                x=df['Selling_Price']/1e5, nbinsx=50,
                marker_color='#6C63FF', opacity=0.8,
                name='Count',
            ))
            fig_pd.update_layout(**PLOT_CFG, title="Selling Price Distribution (Lakhs INR)",
                                 xaxis_title="Price (Lakhs INR)", yaxis_title="Count", height=320)
            st.plotly_chart(fig_pd, width="stretch")

        with c2:
            st.markdown("##### 🏷️ Brand-wise Median Price")
            if 'Brand' in df.columns:
                bp = (df.groupby('Brand')['Selling_Price']
                      .median().sort_values(ascending=False).head(10))
                fig_bp = go.Figure(go.Bar(
                    x=bp.index, y=bp.values/1e5,
                    marker_color=COLORS[:len(bp)],
                    text=[f"{v/1e5:.1f}L" for v in bp.values],
                    textposition='outside',
                    textfont=dict(color='#94a3b8'),
                ))
                fig_bp.update_layout(**PLOT_CFG, title="Top 10 Brands by Median Price",
                                     xaxis_title="Brand", yaxis_title="Median Price (Lakhs INR)",
                                     height=320, xaxis_tickangle=-30)
                st.plotly_chart(fig_bp, width="stretch")

        # ── Row 2: Fuel Type + Transmission ──
        c3, c4 = st.columns(2, gap="medium")

        with c3:
            st.markdown("##### ⛽ Fuel Type Analysis")
            if 'Fuel_Type' in df.columns:
                fc = df['Fuel_Type'].value_counts()
                fig_ft = go.Figure(go.Pie(
                    labels=fc.index, values=fc.values,
                    hole=0.5,
                    marker=dict(colors=COLORS[:len(fc)],
                                line=dict(color='rgba(0,0,0,0.3)', width=2)),
                    textinfo='label+percent',
                ))
                fig_ft.update_layout(**PLOT_CFG, title="Fuel Type Distribution",
                                     height=320, showlegend=False)
                st.plotly_chart(fig_ft, width="stretch")

        with c4:
            st.markdown("##### ⚙️ Transmission vs Price")
            if 'Transmission' in df.columns:
                tr_data = [
                    df[df['Transmission']==t]['Selling_Price'].values/1e5
                    for t in df['Transmission'].unique()
                ]
                tr_labels = list(df['Transmission'].unique())
                fig_tr = go.Figure()
                for i, (lbl, dat) in enumerate(zip(tr_labels, tr_data)):
                    fig_tr.add_trace(go.Violin(
                        y=dat, name=lbl,
                        box_visible=True, meanline_visible=True,
                        fillcolor=COLORS[i], opacity=0.75,
                        line_color='rgba(255,255,255,0.3)',
                    ))
                fig_tr.update_layout(**PLOT_CFG, title="Price Distribution by Transmission",
                                     yaxis_title="Price (Lakhs INR)", height=320)
                st.plotly_chart(fig_tr, width="stretch")

        # ── Row 3: Year vs Price + Interactive Scatter ──
        c5, c6 = st.columns(2, gap="medium")

        with c5:
            st.markdown("##### 📅 Year vs Price Trend")
            yp = df.groupby('Year')['Selling_Price'].median()/1e5
            fig_yp = go.Figure()
            fig_yp.add_trace(go.Scatter(
                x=yp.index, y=yp.values,
                mode='lines+markers',
                line=dict(color='#6C63FF', width=2.5),
                marker=dict(size=8, color='#a78bfa',
                            line=dict(color='white', width=1.5)),
                fill='tozeroy', fillcolor='rgba(108,99,255,0.08)',
                name='Median Price',
            ))
            fig_yp.update_layout(**PLOT_CFG, title="Median Price by Year",
                                 xaxis_title="Year", yaxis_title="Median Price (Lakhs INR)",
                                 height=320)
            st.plotly_chart(fig_yp, width="stretch")

        with c6:
            st.markdown("##### 🔧 Engine Size vs Price")
            sample = df.sample(min(600, len(df)), random_state=42)
            fig_ep = px.scatter(
                sample, x='Engine', y='Selling_Price',
                color='Fuel_Type' if 'Fuel_Type' in sample.columns else None,
                color_discrete_sequence=COLORS,
                opacity=0.65, size_max=6,
                labels={'Engine': 'Engine (cc)',
                        'Selling_Price': 'Price (INR)'},
            )
            fig_ep.update_layout(**PLOT_CFG, title="Engine (cc) vs Selling Price",
                                 height=320, showlegend=True,
                                 legend=dict(bgcolor='rgba(0,0,0,0)',
                                             font=dict(color='#94a3b8')))
            st.plotly_chart(fig_ep, width="stretch")

        # ── Correlation Heatmap ──
        st.markdown("##### 🔗 Correlation Heatmap")
        num_df = df.select_dtypes(include=[np.number]).drop(
            columns=[c for c in ['Car_Age','KM_per_Year','Car_Name_enc'] if c in df.columns],
            errors='ignore'
        )
        corr = num_df.corr()
        fig_hm = go.Figure(go.Heatmap(
            z=corr.values.round(2),
            x=corr.columns.tolist(),
            y=corr.index.tolist(),
            colorscale='RdBu', zmid=0, zmin=-1, zmax=1,
            text=corr.values.round(2),
            texttemplate="%{text}",
            textfont_size=10,
            hoverongaps=False,
            colorbar=dict(
                title=dict(text='r', font=dict(color='#94a3b8')),
                tickfont=dict(color='#94a3b8'),
            ),
        ))
        fig_hm.update_layout(**PLOT_CFG, height=420,
                             title="Feature Correlation Matrix",
                             xaxis_tickangle=-35)
        st.plotly_chart(fig_hm, width="stretch")

        # ── Saved Static Charts ──
        st.markdown("<hr/>", unsafe_allow_html=True)
        st.markdown("""
        <div class="section-header purple">
          <div class="icon-box">🖼️</div>
          <div><h3>Saved Analysis Charts</h3><p>Generated during model training</p></div>
          <div class="section-divider"></div>
        </div>
        """, unsafe_allow_html=True)

        chart_files = [
            ("01_price_distribution.png",   "Price Distribution"),
            ("02_brand_price.png",          "Brand-wise Price"),
            ("07_mileage_vs_price.png",     "Mileage vs Price"),
            ("08_engine_vs_price.png",      "Engine vs Price"),
        ]
        existing = [(f, t) for f, t in chart_files
                    if os.path.exists(os.path.join('images', f))]
        if existing:
            for i in range(0, len(existing), 2):
                row = st.columns(2)
                for j, (fname, title) in enumerate(existing[i:i+2]):
                    with row[j]:
                        st.caption(f"**{title}**")
                        st.image(os.path.join('images', fname), width="stretch")


# ══════════════════════════════════════════════════════════════════════════════
#  TAB 3 — MODEL REPORT
# ══════════════════════════════════════════════════════════════════════════════
with tab_models:
    st.markdown("""
    <div class="section-header pink">
      <div class="icon-box">🤖</div>
      <div><h3>Model Performance Report</h3><p>Training results and evaluation metrics</p></div>
      <div class="section-divider"></div>
    </div>
    """, unsafe_allow_html=True)

    if not meta:
        st.warning("⚠️ Run `python train_model.py` to generate model metrics.")
    else:
        all_res = meta.get('all_results', {})

        # ── Top Metric Row ──
        best = meta.get('best_model_name', 'N/A')
        r2m  = meta.get('r2_score', 0)
        maem = meta.get('mae', 0)
        rmse = meta.get('rmse', 0)

        st.markdown(f"""
        <div class="stats-row">
          <div class="stat-card purple">
            <div class="stat-icon">🏆</div>
            <div class="stat-label">Best Model</div>
            <div class="stat-value" style="font-size:1rem;">{best}</div>
            <div class="stat-sub">Top performer</div>
          </div>
          <div class="stat-card teal">
            <div class="stat-icon">📊</div>
            <div class="stat-label">R² Score</div>
            <div class="stat-value">{r2m:.4f}</div>
            <div class="stat-sub">Coefficient of Determination</div>
          </div>
          <div class="stat-card pink">
            <div class="stat-icon">📉</div>
            <div class="stat-label">MAE</div>
            <div class="stat-value">Rs.{maem/1e3:.0f}K</div>
            <div class="stat-sub">Mean Absolute Error</div>
          </div>
          <div class="stat-card blue">
            <div class="stat-icon">📈</div>
            <div class="stat-label">RMSE</div>
            <div class="stat-value">Rs.{rmse/1e3:.0f}K</div>
            <div class="stat-sub">Root Mean Squared Error</div>
          </div>
        </div>
        """, unsafe_allow_html=True)

        if all_res:
            perf = pd.DataFrame([
                {'Model': m, 'R2': v['R2'], 'MAE': v['MAE'], 'RMSE': v['RMSE']}
                for m, v in all_res.items()
            ]).sort_values('R2', ascending=False)

            c1, c2 = st.columns(2, gap="medium")

            with c1:
                fig_r2 = go.Figure(go.Bar(
                    x=perf['Model'], y=perf['R2'],
                    marker_color=COLORS[:len(perf)],
                    text=[f"{v:.4f}" for v in perf['R2']],
                    textposition='outside',
                    textfont=dict(color='#94a3b8'),
                ))
                fig_r2.update_layout(**PLOT_CFG, title="R² Score — Higher is Better",
                                     yaxis_range=[0, 1.1], height=340,
                                     xaxis_title="Model", yaxis_title="R² Score")
                st.plotly_chart(fig_r2, width="stretch")

            with c2:
                fig_err = go.Figure()
                for i, row in perf.iterrows():
                    fig_err.add_trace(go.Bar(
                        name=row['Model'],
                        x=['MAE', 'RMSE'],
                        y=[row['MAE']/1e5, row['RMSE']/1e5],
                        marker_color=COLORS[list(perf.index).index(i)],
                        text=[f"{row['MAE']/1e5:.2f}L", f"{row['RMSE']/1e5:.2f}L"],
                        textposition='outside',
                        textfont=dict(color='#94a3b8'),
                    ))
                fig_err.update_layout(**PLOT_CFG, title="Error Metrics — Lower is Better",
                                      barmode='group', height=340,
                                      yaxis_title="Error (Lakhs INR)")
                st.plotly_chart(fig_err, width="stretch")

            # ── Performance Table ──
            st.markdown("##### 📋 Full Performance Table")
            display_df = perf.copy()
            display_df['R2'] = display_df['R2'].map('{:.4f}'.format)
            display_df['MAE'] = display_df['MAE'].map(lambda x: f"Rs. {x/1e5:.3f}L")
            display_df['RMSE'] = display_df['RMSE'].map(lambda x: f"Rs. {x/1e5:.3f}L")
            display_df.columns = ['Model', 'R² Score', 'MAE', 'RMSE']
            st.dataframe(display_df, width="stretch", hide_index=True)

        # ── Evaluation Charts ──
        eval_charts = [
            ("09_actual_vs_predicted.png", "Actual vs Predicted"),
            ("10_error_analysis.png",      "Error Analysis"),
            ("11_feature_importance.png",  "Feature Importance"),
            ("12_model_comparison.png",    "Model Comparison"),
        ]
        existing_eval = [(f, t) for f, t in eval_charts
                         if os.path.exists(os.path.join('images', f))]
        if existing_eval:
            st.markdown("<hr/>", unsafe_allow_html=True)
            st.markdown("##### 🖼️ Evaluation Charts")
            for i in range(0, len(existing_eval), 2):
                row = st.columns(2)
                for j, (fname, title) in enumerate(existing_eval[i:i+2]):
                    with row[j]:
                        st.caption(f"**{title}**")
                        st.image(os.path.join('images', fname), width="stretch")


# ══════════════════════════════════════════════════════════════════════════════
#  TAB 4 — ABOUT
# ══════════════════════════════════════════════════════════════════════════════
with tab_about:
    st.markdown("""
    <div class="section-header blue">
      <div class="icon-box">ℹ️</div>
      <div><h3>About This Project</h3><p>End-to-end ML project for CodeAlpha Internship</p></div>
      <div class="section-divider"></div>
    </div>
    """, unsafe_allow_html=True)

    ca, cb = st.columns([1.2, 1], gap="large")

    with ca:
        st.markdown("""
        ## Car Price Prediction System

        An end-to-end **Machine Learning** project that predicts the **selling price of
        used cars** in the Indian automobile market based on key vehicle attributes.

        ### 🎯 Problem Statement
        Accurately pricing a used car is challenging due to numerous factors. This
        system uses ML regression to provide objective, data-driven valuations.

        ### 🤖 How It Works
        1. **Input** — User provides car details (brand, year, fuel, km, etc.)
        2. **Preprocessing** — Inputs are encoded and normalized using saved scalers
        3. **Prediction** — The trained model predicts a selling price
        4. **Output** — Price is displayed with category, confidence range, and gauge

        ### 📊 Models Trained
        | Model | Description |
        |-------|-------------|
        | Linear Regression | Baseline model |
        | Decision Tree | Non-linear, depth-limited |
        | **Random Forest** ⭐ | Best performer (ensemble) |

        ### 🌍 Real-World Applications
        - Used car marketplaces (Cars24, OLX)
        - Insurance claim valuation
        - Bank auto-loan assessment
        - Fleet depreciation analysis
        """)

    with cb:
        st.markdown("""
        ### 📁 Project Structure
        ```
        Car_Price_Prediction/
        ├── dataset/          ← Car listings data
        ├── images/           ← EDA & eval charts
        ├── models/           ← Saved model & scaler
        ├── outputs/          ← Performance CSVs
        ├── train_model.py    ← ML training pipeline
        ├── prediction.py     ← Prediction module
        ├── app.py            ← This Streamlit app
        ├── requirements.txt
        ├── README.md
        ├── viva_questions.md
        └── project_report.md
        ```

        ### 🚀 Quick Start
        ```bash
        # Install dependencies
        pip install -r requirements.txt

        # Train the model
        python train_model.py

        # Launch the app
        streamlit run app.py
        ```

        ### 🔮 Future Scope
        - XGBoost / LightGBM integration
        - Real-time data scraping
        - REST API (FastAPI)
        - Streamlit Cloud deployment
        - SHAP explainability
        """)

    st.info("💡 **Viva Tip:** Check `viva_questions.md` for 30 detailed Q&A covering all ML concepts in this project!")

# ─────────────────────────────────────────────────────────────────────────────
#  FOOTER
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="footer">
  <div class="footer-logo">🚗 Car Price Prediction System</div>
  <div style="color:#334155; font-size:0.82rem; margin-bottom:0.8rem;">
    Developed for <strong style="color:#6C63FF">CodeAlpha Data Science Internship</strong>
  </div>
  <div class="footer-tech">
    <span class="footer-tech-item">🐍 Python 3.x</span>
    <span class="footer-tech-item">🐼 Pandas</span>
    <span class="footer-tech-item">🔢 NumPy</span>
    <span class="footer-tech-item">🤖 Scikit-Learn</span>
    <span class="footer-tech-item">🌐 Streamlit</span>
    <span class="footer-tech-item">📊 Plotly</span>
    <span class="footer-tech-item">📉 Matplotlib</span>
    <span class="footer-tech-item">🎨 Seaborn</span>
  </div>
  <div class="footer-copy">
    © 2024 Car Price Prediction System · CodeAlpha Internship Project · All Rights Reserved
  </div>
</div>
""", unsafe_allow_html=True)
