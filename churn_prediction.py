import streamlit as st
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="ChurnSight · Telco Intelligence",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
# GLOBAL CSS
# ─────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=DM+Sans:ital,wght@0,300;0,400;0,500;1,300&display=swap');

/* ── Root Variables ── */
:root {
    --bg:        #0a0e1a;
    --surface:   #111827;
    --card:      #161f35;
    --border:    #1e2d4a;
    --accent:    #00d4ff;
    --accent2:   #ff6b6b;
    --accent3:   #00ff9d;
    --text:      #e8eaf0;
    --muted:     #6b7a99;
    --radius:    14px;
}

/* ── Base ── */
html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
    background-color: var(--bg) !important;
    color: var(--text) !important;
}

/* ── Streamlit chrome overrides ── */
.stApp { background: var(--bg) !important; }
section[data-testid="stSidebar"] {
    background: var(--surface) !important;
    border-right: 1px solid var(--border);
}
.block-container { padding-top: 4rem !important; padding-bottom: 2rem !important; }

/* ── Headings ── */
h1,h2,h3,h4 { font-family: 'Syne', sans-serif !important; }

/* ── Inputs ── */
div[data-baseweb="select"] > div,
div[data-baseweb="input"] > div,
input, select, textarea {
    background: var(--card) !important;
    border: 1px solid var(--border) !important;
    border-radius: 8px !important;
    color: var(--text) !important;
}
div[data-baseweb="select"] svg { fill: var(--muted) !important; }

/* ── Slider ── */
div[data-testid="stSlider"] div[role="slider"] {
    background: var(--accent) !important;
}

/* ── Tabs ── */
div[data-baseweb="tab-list"] {
    background: var(--card) !important;
    border-radius: 10px !important;
    padding: 4px !important;
}
div[data-baseweb="tab"] {
    color: var(--muted) !important;
    font-family: 'Syne', sans-serif !important;
    font-weight: 600 !important;
}
div[aria-selected="true"] {
    background: var(--border) !important;
    color: var(--accent) !important;
    border-radius: 8px !important;
}

/* ── Buttons ── */
.stButton > button {
    font-family: 'Syne', sans-serif !important;
    font-weight: 700 !important;
    font-size: 1rem !important;
    background: linear-gradient(135deg, #00d4ff 0%, #006bff 100%) !important;
    color: #000 !important;
    border: none !important;
    border-radius: 10px !important;
    padding: 0.65rem 2.2rem !important;
    letter-spacing: 0.5px !important;
    transition: opacity 0.2s !important;
}
.stButton > button:hover { opacity: 0.85 !important; }

/* ── Custom card HTML component ── */
.stat-card {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 1.4rem 1.6rem;
    margin-bottom: 1rem;
}
.stat-card .label {
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 2px;
    text-transform: uppercase;
    color: var(--muted);
    margin-bottom: 0.5rem;
}
.stat-card .value {
    font-family: 'Syne', sans-serif;
    font-size: 2.4rem;
    font-weight: 800;
    line-height: 1;
}
.result-banner {
    border-radius: var(--radius);
    padding: 2rem 2.4rem;
    margin: 1.5rem 0;
    display: flex;
    align-items: center;
    gap: 1.5rem;
}
.risk-high  { background: linear-gradient(135deg,#2a0f0f,#1a0505); border:1px solid #ff4444; }
.risk-low   { background: linear-gradient(135deg,#0a1f14,#050f0a); border:1px solid #00cc7a; }
.risk-emoji { font-size: 3rem; line-height: 1; }
.risk-title { font-family: 'Syne', sans-serif; font-size: 1.5rem; font-weight: 800; margin-bottom:0.2rem; }
.risk-sub   { color: var(--muted); font-size: 0.9rem; }
.reason-chip {
    display:inline-block;
    background: rgba(0,212,255,0.08);
    border:1px solid rgba(0,212,255,0.25);
    border-radius:50px;
    padding:0.3rem 0.9rem;
    font-size:0.78rem;
    margin:0.25rem;
    color: var(--accent);
}
.reason-chip.danger {
    background: rgba(255,107,107,0.08);
    border-color: rgba(255,107,107,0.3);
    color: var(--accent2);
}
.section-title {
    font-family: 'Syne', sans-serif;
    font-size: 0.7rem;
    font-weight: 700;
    letter-spacing: 3px;
    text-transform: uppercase;
    color: var(--muted);
    margin: 1.6rem 0 0.8rem;
}
html, body {
    overflow: auto !important;
}
section.main {
    padding-top: 2rem;
}
hr.divider {
    border: none;
    border-top: 1px solid var(--border);
    margin: 1.2rem 0;
}
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# LOAD MODEL & SCALER
# ─────────────────────────────────────────────
@st.cache_resource
def load_artifacts():
    with open("churn_model.pkl", "rb") as f:
        model = pickle.load(f)
    with open("scaler.pkl", "rb") as f:
        scaler = pickle.load(f)
    return model, scaler

try:
    model, scaler = load_artifacts()
    model_loaded = True
except Exception as e:
    model_loaded = False
    load_error = str(e)


# ─────────────────────────────────────────────
# FEATURE ENGINEERING (mirrors training pipeline)
# ─────────────────────────────────────────────
CATEGORICAL_MAP = {
    "gender":            {"Male": 1, "Female": 0},
    "Partner":           {"Yes": 1, "No": 0},
    "Dependents":        {"Yes": 1, "No": 0},
    "PhoneService":      {"Yes": 1, "No": 0},
    "MultipleLines":     {"No phone service": 0, "No": 1, "Yes": 2},
    "InternetService":   {"No": 0, "DSL": 1, "Fiber optic": 2},
    "OnlineSecurity":    {"No internet service": 0, "No": 1, "Yes": 2},
    "OnlineBackup":      {"No internet service": 0, "No": 1, "Yes": 2},
    "DeviceProtection":  {"No internet service": 0, "No": 1, "Yes": 2},
    "TechSupport":       {"No internet service": 0, "No": 1, "Yes": 2},
    "StreamingTV":       {"No internet service": 0, "No": 1, "Yes": 2},
    "StreamingMovies":   {"No internet service": 0, "No": 1, "Yes": 2},
    "Contract":          {"Month-to-month": 0, "One year": 1, "Two year": 2},
    "PaperlessBilling":  {"Yes": 1, "No": 0},
    "PaymentMethod":     {
        "Electronic check": 0,
        "Mailed check": 1,
        "Bank transfer (automatic)": 2,
        "Credit card (automatic)": 3,
    },
}

TENURE_BINS   = [0, 12, 24, 48, 60, 72]
TENURE_LABELS = [0, 1, 2, 3, 4]


FEATURE_ORDER = [
    "gender", "SeniorCitizen", "Partner", "Dependents", "tenure",
    "PhoneService", "MultipleLines", "InternetService",
    "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies",
    "Contract", "PaperlessBilling", "PaymentMethod",
    "MonthlyCharges", "TotalCharges"
]

def build_feature_vector(inp: dict) -> np.ndarray:
    row = {
        "gender": CATEGORICAL_MAP["gender"][inp["gender"]],
        "SeniorCitizen": inp["SeniorCitizen"],
        "Partner": CATEGORICAL_MAP["Partner"][inp["Partner"]],
        "Dependents": CATEGORICAL_MAP["Dependents"][inp["Dependents"]],
        "tenure": inp["tenure"],
        "PhoneService": CATEGORICAL_MAP["PhoneService"][inp["PhoneService"]],
        "MultipleLines": CATEGORICAL_MAP["MultipleLines"][inp["MultipleLines"]],
        "InternetService": CATEGORICAL_MAP["InternetService"][inp["InternetService"]],
        "OnlineSecurity": CATEGORICAL_MAP["OnlineSecurity"][inp["OnlineSecurity"]],
        "OnlineBackup": CATEGORICAL_MAP["OnlineBackup"][inp["OnlineBackup"]],
        "DeviceProtection": CATEGORICAL_MAP["DeviceProtection"][inp["DeviceProtection"]],
        "TechSupport": CATEGORICAL_MAP["TechSupport"][inp["TechSupport"]],
        "StreamingTV": CATEGORICAL_MAP["StreamingTV"][inp["StreamingTV"]],
        "StreamingMovies": CATEGORICAL_MAP["StreamingMovies"][inp["StreamingMovies"]],
        "Contract": CATEGORICAL_MAP["Contract"][inp["Contract"]],
        "PaperlessBilling": CATEGORICAL_MAP["PaperlessBilling"][inp["PaperlessBilling"]],
        "PaymentMethod": CATEGORICAL_MAP["PaymentMethod"][inp["PaymentMethod"]],
        "MonthlyCharges": inp["MonthlyCharges"],
        "TotalCharges": inp["TotalCharges"],
    }

    return np.array([row[col] for col in FEATURE_ORDER]).reshape(1, -1)


# ─────────────────────────────────────────────
# CHURN REASONS ENGINE
# ─────────────────────────────────────────────
def get_churn_reasons(inp: dict, proba: float) -> list[dict]:
    reasons = []
    if inp["Contract"] == "Month-to-month":
        reasons.append({"text": "Month-to-month contract", "risk": True, "detail": "Short-term contracts have 3× higher churn rate"})
    if inp["InternetService"] == "Fiber optic" and inp["OnlineSecurity"] == "No":
        reasons.append({"text": "Fiber + no security", "risk": True, "detail": "Fiber users without security add-ons churn more often"})
    if inp["tenure"] < 12:
        reasons.append({"text": "New customer (<12 mo)", "risk": True, "detail": "First year is the highest-risk retention window"})
    if inp["PaymentMethod"] == "Electronic check":
        reasons.append({"text": "Electronic check payment", "risk": True, "detail": "Most churners pay by e-check vs auto-pay"})
    if inp["TechSupport"] in ("No", "No internet service"):
        reasons.append({"text": "No tech support", "risk": True, "detail": "Lack of support increases frustration and exit probability"})
    if inp["MonthlyCharges"] > 75:
        reasons.append({"text": f"High monthly charge (${inp['MonthlyCharges']:.0f})", "risk": True, "detail": "Charges above $75 correlate with price sensitivity"})
    if inp["PaperlessBilling"] == "Yes":
        reasons.append({"text": "Paperless billing", "risk": True, "detail": "Paperless customers are more digitally active and comparison-shop"})

    # Protective factors
    if inp["Contract"] in ("One year", "Two year"):
        reasons.append({"text": "Long-term contract", "risk": False, "detail": "Committed customers are 60% less likely to churn"})
    if inp["tenure"] > 36:
        reasons.append({"text": "Loyal customer (>3 yr)", "risk": False, "detail": "Long tenure is the strongest retention signal"})
    if inp["OnlineSecurity"] == "Yes":
        reasons.append({"text": "Online security enabled", "risk": False, "detail": "Security add-ons increase perceived value"})
    if inp["PaymentMethod"] in ("Bank transfer (automatic)", "Credit card (automatic)"):
        reasons.append({"text": "Auto-payment enrolled", "risk": False, "detail": "Auto-pay customers rarely churn deliberately"})

    return reasons


# ─────────────────────────────────────────────
# MATPLOTLIB DARK THEME HELPER
# ─────────────────────────────────────────────
def dark_fig(w=6, h=3.5):
    fig, ax = plt.subplots(figsize=(w, h))
    fig.patch.set_facecolor("#161f35")
    ax.set_facecolor("#161f35")
    ax.tick_params(colors="#6b7a99", labelsize=9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for spine in ["left", "bottom"]:
        ax.spines[spine].set_color("#1e2d4a")
    ax.xaxis.label.set_color("#6b7a99")
    ax.yaxis.label.set_color("#6b7a99")
    ax.title.set_color("#e8eaf0")
    return fig, ax


# ─────────────────────────────────────────────
# GAUGE CHART
# ─────────────────────────────────────────────
def render_gauge(proba: float):
    fig, ax = plt.subplots(figsize=(4.5, 2.8), subplot_kw={"aspect": "equal"})
    fig.patch.set_facecolor("#161f35")
    ax.set_facecolor("#161f35")
    ax.axis("off")

    # Background arc
    theta = np.linspace(np.pi, 0, 200)
    ax.plot(np.cos(theta), np.sin(theta), lw=18, color="#1e2d4a", solid_capstyle="round")

    # Filled arc
    theta_fill = np.linspace(np.pi, np.pi - proba * np.pi, 200)
    color = "#ff4444" if proba > 0.6 else "#ffaa00" if proba > 0.35 else "#00cc7a"
    ax.plot(np.cos(theta_fill), np.sin(theta_fill), lw=18, color=color, solid_capstyle="round")

    # Needle
    angle = np.pi - proba * np.pi
    ax.annotate("", xy=(0.62 * np.cos(angle), 0.62 * np.sin(angle)),
                xytext=(0, 0),
                arrowprops=dict(arrowstyle="-|>", color="#e8eaf0", lw=2,
                                mutation_scale=12))
    ax.plot(0, 0, "o", color="#e8eaf0", ms=7, zorder=5)

    # Labels
    ax.text(-1.05, -0.2, "0%", ha="center", va="center", color="#6b7a99", fontsize=9)
    ax.text(1.05, -0.2, "100%", ha="center", va="center", color="#6b7a99", fontsize=9)
    ax.text(0, -0.35, f"{proba*100:.1f}%", ha="center", va="center",
            color=color, fontsize=22, fontweight="bold",
            fontfamily="DejaVu Sans")
    ax.text(0, -0.58, "C H U R N   P R O B A B I L I T Y",
        ha="center", va="center",
        color="#6b7a99", fontsize=7, fontweight="bold")

    ax.set_xlim(-1.3, 1.3)
    ax.set_ylim(-0.75, 1.15)
    return fig


# ─────────────────────────────────────────────
# FEATURE IMPORTANCE CHART
# ─────────────────────────────────────────────
def render_feature_importance():
    features = ["Contract", "InternetService", "OnlineSecurity", "tenure_group",
                "PhoneService", "PaymentMethod", "TechSupport",
                "MonthlyCharges_per_tenure", "MultipleLines", "PaperlessBilling"]
    importances = [0.41, 0.065, 0.062, 0.058, 0.055, 0.052, 0.038, 0.032, 0.028, 0.025]
    colors = ["#00d4ff" if i == 0 else "#006bff" if imp > 0.05 else "#1e3a5f"
              for i, imp in enumerate(importances)]

    fig, ax = dark_fig(7, 3.8)
    bars = ax.barh(features[::-1], importances[::-1], color=colors[::-1],
                   height=0.6, edgecolor="none")
    for bar, val in zip(bars, importances[::-1]):
        ax.text(val + 0.005, bar.get_y() + bar.get_height() / 2,
                f"{val:.3f}", va="center", color="#6b7a99", fontsize=8)
    ax.set_xlabel("Importance Score", fontsize=9)
    ax.set_title("Top Feature Importances (XGBoost)", fontsize=11, fontweight="bold", pad=12)
    ax.set_xlim(0, 0.48)
    fig.tight_layout()
    return fig


# ─────────────────────────────────────────────
# MODEL ACCURACY CHART
# ─────────────────────────────────────────────
def render_model_comparison():
    models = ["Logistic\nRegression", "Decision\nTree", "Random\nForest", "SVM", "XGBoost"]
    acc_7030 = [0.7881, 0.7878, 0.8544, 0.8135, 0.8548]
    acc_8020 = [0.7962, 0.8082, 0.8594, 0.8193, 0.8618]

    x = np.arange(len(models))
    w = 0.35
    fig, ax = dark_fig(7, 3.8)
    bars1 = ax.bar(x - w/2, acc_7030, w, color="#006bff", alpha=0.9, label="70:30 Split", edgecolor="none")
    bars2 = ax.bar(x + w/2, acc_8020, w, color="#00d4ff", alpha=0.9, label="80:20 Split", edgecolor="none")
    ax.set_xticks(x)
    ax.set_xticklabels(models, fontsize=8)
    ax.set_ylabel("Accuracy", fontsize=9)
    ax.set_ylim(0.7, 0.9)
    ax.set_title("Model Accuracy Comparison", fontsize=11, fontweight="bold", pad=12)
    ax.legend(frameon=False, labelcolor="#e8eaf0", fontsize=8)
    ax.axhline(0.8618, ls="--", color="#ff6b6b", lw=1, alpha=0.7, label="Best")
    for b in [*bars1, *bars2]:
        ax.text(b.get_x() + b.get_width()/2, b.get_height() + 0.002,
                f"{b.get_height():.3f}", ha="center", va="bottom", color="#6b7a99", fontsize=7)
    fig.tight_layout()
    return fig


# ─────────────────────────────────────────────
# CROSS-VALIDATION CHART
# ─────────────────────────────────────────────
def render_cv_scores():
    scores = [0.86183575, 0.85603865, 0.86714976, 0.84050266, 0.85161914]
    folds = np.arange(1, 6)
    mean = np.mean(scores)

    fig, ax = dark_fig(6, 3.5)
    ax.bar(folds, scores, color=["#00d4ff" if s >= mean else "#006bff" for s in scores],
           edgecolor="none", width=0.5)
    ax.axhline(mean, ls="--", color="#ff6b6b", lw=1.5, label=f"Mean = {mean:.4f}")
    ax.set_xlabel("Fold Number", fontsize=9)
    ax.set_ylabel("Accuracy", fontsize=9)
    ax.set_title("5-Fold Stratified Cross-Validation", fontsize=11, fontweight="bold", pad=12)
    ax.set_ylim(0.82, 0.88)
    ax.set_xticks(folds)
    for i, s in enumerate(scores):
        ax.text(folds[i], s + 0.001, f"{s:.4f}", ha="center", va="bottom", color="#e8eaf0", fontsize=8)
    ax.legend(frameon=False, labelcolor="#e8eaf0", fontsize=9)
    fig.tight_layout()
    return fig


# ─────────────────────────────────────────────
# CONFUSION MATRIX CHART
# ─────────────────────────────────────────────
def render_confusion_matrix():
    cm = np.array([[854, 167], [125, 924]])
    fig, ax = dark_fig(4.5, 3.8)
    im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1000)
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xticklabels(["No Churn", "Churn"], fontsize=9)
    ax.set_yticklabels(["No Churn", "Churn"], fontsize=9)
    ax.set_xlabel("Predicted", fontsize=9)
    ax.set_ylabel("Actual", fontsize=9)
    ax.set_title("Confusion Matrix (Test Set)", fontsize=11, fontweight="bold", pad=12)
    for i in range(2):
        for j in range(2):
            color = "white" if cm[i, j] > 500 else "#e8eaf0"
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color=color, fontsize=14, fontweight="bold")
    fig.tight_layout()
    return fig


# ─────────────────────────────────────────────
# SIDEBAR — HEADER
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style="text-align:center;padding:1.2rem 0 0.5rem;">
        <div style="font-size:2.4rem">📡</div>
        <div style="font-family:'Syne',sans-serif;font-size:1.3rem;font-weight:800;
                    letter-spacing:1px;color:#e8eaf0;">ChurnSight</div>
        <div style="font-size:0.72rem;color:#6b7a99;letter-spacing:3px;
                    text-transform:uppercase;margin-top:2px;">Telco Intelligence</div>
    </div>
    <hr style="border:none;border-top:1px solid #1e2d4a;margin:1rem 0;">
    """, unsafe_allow_html=True)

    if not model_loaded:
        st.error(f"⚠️ Model files not found.\n\n`{load_error}`\n\nPlace `churn_model.pkl` and `scaler.pkl` in the same directory.")
        st.stop()

    st.markdown('<div class="section-title">👤 Customer Profile</div>', unsafe_allow_html=True)
    gender       = st.selectbox("Gender", ["Male", "Female"])
    senior       = st.selectbox("Senior Citizen", ["No", "Yes"])
    partner      = st.selectbox("Partner", ["Yes", "No"])
    dependents   = st.selectbox("Dependents", ["Yes", "No"])

    st.markdown('<div class="section-title">📦 Services</div>', unsafe_allow_html=True)
    phone_svc    = st.selectbox("Phone Service", ["Yes", "No"])
    multi_lines  = st.selectbox("Multiple Lines", ["No", "Yes", "No phone service"])
    internet     = st.selectbox("Internet Service", ["Fiber optic", "DSL", "No"])

    no_inet = internet == "No"
    sec_opt  = ["No internet service", "No", "Yes"] if no_inet else ["No", "Yes"]
    security    = st.selectbox("Online Security", sec_opt)
    backup      = st.selectbox("Online Backup", sec_opt)
    device_prot = st.selectbox("Device Protection", sec_opt)
    tech_sup    = st.selectbox("Tech Support", sec_opt)
    tv          = st.selectbox("Streaming TV", sec_opt)
    movies      = st.selectbox("Streaming Movies", sec_opt)

    st.markdown('<div class="section-title">💳 Billing</div>', unsafe_allow_html=True)
    contract    = st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
    paperless   = st.selectbox("Paperless Billing", ["Yes", "No"])
    payment     = st.selectbox("Payment Method", [
        "Electronic check", "Mailed check",
        "Bank transfer (automatic)", "Credit card (automatic)"])

    st.markdown('<div class="section-title">💰 Financials</div>', unsafe_allow_html=True)
    tenure  = st.slider("Tenure (months)", 0, 72, 12)
    monthly = st.slider("Monthly Charges ($)", 18.0, 120.0, 65.0, step=0.5)
    total   = st.slider("Total Charges ($)", 0.0, 9000.0, float(monthly * tenure), step=10.0)

    st.markdown("<br>", unsafe_allow_html=True)
    predict_btn = st.button("🔍  Predict Churn Risk", use_container_width=True)


# ─────────────────────────────────────────────
# MAIN — HEADER
# ─────────────────────────────────────────────
st.markdown("""
<div style="display:flex;align-items:center;gap:1rem;margin-bottom:0.5rem;">
    <div>
        <div style="font-family:'Syne',sans-serif;font-size:2rem;font-weight:800;
                    line-height:1.1;color:#e8eaf0;">Customer Churn Intelligence</div>
        <div style="color:#6b7a99;font-size:0.88rem;margin-top:4px;">
            XGBoost · AUC 0.939 · CV Accuracy 85.5% · Telco Dataset
        </div>
    </div>
</div>
<hr style="border:none;border-top:1px solid #1e2d4a;margin:0.6rem 0 1.4rem;">
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# TABS
# ─────────────────────────────────────────────
tab1, tab2, tab3 = st.tabs(["🎯  Prediction", "📊  Model Analytics", "ℹ️  About"])

# ══════════════════════════════════════════════
# TAB 1 — PREDICTION
# ══════════════════════════════════════════════
with tab1:
    if predict_btn:
        inp = {
            "gender": gender, "SeniorCitizen": 1 if senior == "Yes" else 0,
            "Partner": partner, "Dependents": dependents,
            "tenure": tenure, "PhoneService": phone_svc,
            "MultipleLines": multi_lines, "InternetService": internet,
            "OnlineSecurity": security, "OnlineBackup": backup,
            "DeviceProtection": device_prot, "TechSupport": tech_sup,
            "StreamingTV": tv, "StreamingMovies": movies,
            "Contract": contract, "PaperlessBilling": paperless,
            "PaymentMethod": payment, "MonthlyCharges": monthly,
            "TotalCharges": total,
        }

        try:
            X = build_feature_vector(inp)
            X_scaled = scaler.transform(X)
            pred   = model.predict(X_scaled)[0]
            proba  = model.predict_proba(X_scaled)[0][1]
        except Exception as e:
            st.error(f"Prediction error: {e}")
            st.stop()

        reasons = get_churn_reasons(inp, proba)

        # ── Result banner ──
        if pred == 1:
            risk_cls   = "risk-high"
            emoji      = "⚠️"
            risk_label = "High Churn Risk"
            risk_desc  = "This customer shows strong signals of leaving. Immediate retention action recommended."
            color_hex  = "#ff4444"
        else:
            risk_cls   = "risk-low"
            emoji      = "✅"
            risk_label = "Low Churn Risk"
            risk_desc  = "This customer appears stable. Continue delivering value to maintain loyalty."
            color_hex  = "#00cc7a"

        st.markdown(f"""
        <div class="result-banner {risk_cls}">
            <div class="risk-emoji">{emoji}</div>
            <div>
                <div class="risk-title" style="color:{color_hex};">{risk_label}</div>
                <div class="risk-sub">{risk_desc}</div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        # ── Two columns: gauge + key metrics ──
        col_g, col_m = st.columns([1, 1.2])

        with col_g:
            st.pyplot(render_gauge(proba), use_container_width=True)

        with col_m:
            st.markdown('<div class="section-title">Key Metrics</div>', unsafe_allow_html=True)
            col1, col2 = st.columns(2)
            with col1:
                st.markdown(f"""<div class="stat-card">
                    <div class="label">Churn Prob.</div>
                    <div class="value" style="color:{color_hex};">{proba*100:.1f}<span style="font-size:1.2rem">%</span></div>
                </div>""", unsafe_allow_html=True)
                st.markdown(f"""<div class="stat-card">
                    <div class="label">Tenure</div>
                    <div class="value" style="color:#00d4ff;">{tenure}<span style="font-size:1.2rem"> mo</span></div>
                </div>""", unsafe_allow_html=True)
            with col2:
                st.markdown(f"""<div class="stat-card">
                    <div class="label">Confidence</div>
                    <div class="value" style="color:#e8eaf0;">{max(proba, 1-proba)*100:.1f}<span style="font-size:1.2rem">%</span></div>
                </div>""", unsafe_allow_html=True)
                st.markdown(f"""<div class="stat-card">
                    <div class="label">Monthly $</div>
                    <div class="value" style="color:#00d4ff;">${monthly:.0f}</div>
                </div>""", unsafe_allow_html=True)

        # ── Reasons ──
        st.markdown('<div class="section-title">🔍 Key Influencing Factors</div>', unsafe_allow_html=True)

        risk_reasons = [r for r in reasons if r["risk"]]
        safe_reasons = [r for r in reasons if not r["risk"]]

        rc1, rc2 = st.columns(2)
        with rc1:
            if risk_reasons:
                st.markdown("**🔴 Risk Signals**")
                chips = "".join(f'<span class="reason-chip danger">⚠ {r["text"]}</span>' for r in risk_reasons)
                st.markdown(f'<div style="margin-bottom:0.6rem;">{chips}</div>', unsafe_allow_html=True)
                for r in risk_reasons:
                    st.markdown(f'<div style="color:#6b7a99;font-size:0.78rem;margin:0.15rem 0 0 0.5rem;">· {r["detail"]}</div>', unsafe_allow_html=True)
        with rc2:
            if safe_reasons:
                st.markdown("**🟢 Protective Factors**")
                chips = "".join(f'<span class="reason-chip">✓ {r["text"]}</span>' for r in safe_reasons)
                st.markdown(f'<div style="margin-bottom:0.6rem;">{chips}</div>', unsafe_allow_html=True)
                for r in safe_reasons:
                    st.markdown(f'<div style="color:#6b7a99;font-size:0.78rem;margin:0.15rem 0 0 0.5rem;">· {r["detail"]}</div>', unsafe_allow_html=True)

        # ── Probability bar breakdown ──
        st.markdown('<div class="section-title">📈 Probability Breakdown</div>', unsafe_allow_html=True)
        fig_bar, ax_bar = dark_fig(8, 1.4)
        ax_bar.barh([0], [proba], color=color_hex, height=0.55, edgecolor="none")
        ax_bar.barh([0], [1 - proba], left=[proba], color="#1e2d4a", height=0.55, edgecolor="none")
        ax_bar.text(proba / 2, 0, f"Churn {proba*100:.1f}%", ha="center", va="center",
                    color="white", fontsize=9, fontweight="bold")
        ax_bar.text(proba + (1 - proba) / 2, 0, f"Stay {(1-proba)*100:.1f}%",
                    ha="center", va="center", color="#6b7a99", fontsize=9)
        ax_bar.set_xlim(0, 1)
        ax_bar.axis("off")
        fig_bar.tight_layout(pad=0)
        st.pyplot(fig_bar, use_container_width=True)

        # ── Recommendation ──
        st.markdown('<hr class="divider">', unsafe_allow_html=True)
        st.markdown('<div class="section-title">💡 Retention Recommendations</div>', unsafe_allow_html=True)

        recs = []
        if contract == "Month-to-month":
            recs.append("Offer a discounted **annual or 2-year contract** to lock in loyalty.")
        if payment == "Electronic check":
            recs.append("Incentivise switching to **automatic bank transfer** — reduces friction and churn.")
        if internet == "Fiber optic" and security == "No":
            recs.append("Bundle **Online Security** at a promotional rate for fiber customers.")
        if tech_sup in ("No", "No internet service"):
            recs.append("Provide a **free 3-month Tech Support trial** to increase perceived value.")
        if tenure < 12:
            recs.append("Engage with an **onboarding loyalty program** in the critical first year.")
        if monthly > 75:
            recs.append("Review pricing — consider a **loyalty discount** to address price sensitivity.")
        if not recs:
            recs.append("Customer is low-risk. Maintain engagement with periodic satisfaction surveys.")

        for r in recs:
            st.markdown(f"→ {r}")

    else:
        # Placeholder state
        st.markdown("""
        <div style="text-align:center;padding:4rem 2rem;color:#1e2d4a;">
            <div style="font-size:4rem;margin-bottom:1rem;">📡</div>
            <div style="font-family:'Syne',sans-serif;font-size:1.3rem;font-weight:700;
                        color:#2a3a5a;margin-bottom:0.5rem;">
                Configure the customer profile in the sidebar
            </div>
            <div style="color:#1e2d4a;font-size:0.88rem;">
                Fill in the details and click <strong style="color:#006bff;">Predict Churn Risk</strong> to get started
            </div>
        </div>
        """, unsafe_allow_html=True)


# ══════════════════════════════════════════════
# TAB 2 — MODEL ANALYTICS
# ══════════════════════════════════════════════
with tab2:
    st.markdown('<div class="section-title">📊 Model Performance Overview</div>', unsafe_allow_html=True)

    # KPI row
    k1, k2, k3, k4 = st.columns(4)
    kpis = [
        ("Best Model", "XGBoost", "#00d4ff"),
        ("CV Accuracy", "85.54%", "#00ff9d"),
        ("ROC-AUC", "0.939", "#ffaa00"),
        ("Hyperparams", "100 est / lr 0.1", "#e8eaf0"),
    ]
    for col, (label, val, color) in zip([k1, k2, k3, k4], kpis):
        with col:
            st.markdown(f"""<div class="stat-card">
                <div class="label">{label}</div>
                <div class="value" style="color:{color};font-size:1.6rem;">{val}</div>
            </div>""", unsafe_allow_html=True)

    # Charts row 1
    ca, cb = st.columns(2)
    with ca:
        st.pyplot(render_model_comparison(), use_container_width=True)
    with cb:
        st.pyplot(render_cv_scores(), use_container_width=True)

    # Charts row 2
    cc, cd = st.columns(2)
    with cc:
        st.pyplot(render_feature_importance(), use_container_width=True)
    with cd:
        st.pyplot(render_confusion_matrix(), use_container_width=True)

    # Model results table
    st.markdown('<div class="section-title">📋 Detailed Model Results</div>', unsafe_allow_html=True)
    results_data = {
        "Split":    ["70-30"]*5 + ["80-20"]*5,
        "Model":    ["Logistic Regression","Decision Tree","Random Forest","SVM","XGBoost"]*2,
        "Accuracy": [0.7881,0.7878,0.8544,0.8135,0.8548,
                     0.7962,0.8082,0.8594,0.8193,0.8618],
        "MSE":      [0.2119,0.2122,0.1456,0.1865,0.1453,
                     0.2039,0.1918,0.1406,0.1807,0.1382],
        "RMSE":     [0.4603,0.4607,0.3816,0.4318,0.3811,
                     0.4515,0.4379,0.3749,0.4251,0.3717],
    }
    df_results = pd.DataFrame(results_data)
    df_results["Accuracy"] = df_results["Accuracy"].map("{:.4f}".format)
    df_results["MSE"]      = df_results["MSE"].map("{:.4f}".format)
    df_results["RMSE"]     = df_results["RMSE"].map("{:.4f}".format)
    st.dataframe(df_results, use_container_width=True, hide_index=True)


# ══════════════════════════════════════════════
# TAB 3 — ABOUT
# ══════════════════════════════════════════════
with tab3:
    col_a, col_b = st.columns([1.5, 1])
    with col_a:
        st.markdown("""
### About This Application

**ChurnSight** is a machine learning–powered churn prediction tool built on the **Telco Customer Churn** dataset.
It predicts whether a telecom customer is likely to cancel their subscription based on their profile, services, and billing information.

#### Pipeline Summary
- **Dataset**: Telco Customer Churn (7,043 records, 21 features)
- **Preprocessing**: Missing value imputation, label encoding, feature engineering (charges per tenure, tenure grouping)
- **Balancing**: SMOTE oversampling to address class imbalance
- **Models Trained**: Logistic Regression, Decision Tree, Random Forest, SVM, XGBoost
- **Best Model**: XGBoost (Grid Search tuned)
- **Final CV Accuracy**: 85.54%  |  **AUC**: 0.939

#### Hyperparameter Tuning
| Method | Best Params |
|--------|-------------|
| RandomizedSearchCV | n_est=100, max_depth=10, lr=0.1 |
| GridSearchCV | n_est=100, max_depth=10, lr=0.1 |

#### Feature Importance (Top 3)
1. **Contract type** — by far the strongest predictor (importance ~0.41)
2. **Internet Service** — fiber optic users churn more
3. **Online Security** — absence strongly correlates with churn
        """)
    with col_b:
        st.markdown("""
### Tech Stack
        """)
        techs = ["Python 3", "scikit-learn", "XGBoost", "imbalanced-learn (SMOTE)",
                 "pandas / numpy", "Streamlit", "matplotlib"]
        for t in techs:
            st.markdown(f'<span class="reason-chip">{t}</span>', unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("""
### Confusion Matrix (Test Set)
| | Pred: No Churn | Pred: Churn |
|--|--|--|
| **Actual: No Churn** | 854 ✅ | 167 ❌ |
| **Actual: Churn** | 125 ❌ | 924 ✅ |

*Precision: 84.7% · Recall: 88.1% · F1: 86.4%*
        """)