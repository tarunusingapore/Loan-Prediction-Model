"""
app.py — Personal Loan Approval Predictor
==========================================
Streamlit dashboard.

Local run:
    streamlit run app.py

Deploy to Streamlit Community Cloud:
    1. Push this repo to GitHub
    2. Go to https://share.streamlit.io → "New app"
    3. Point to your repo + app.py
"""

import pickle
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st

# ─────────────────────────────────────────────
# Page config (must be first Streamlit call)
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Loan Approval Predictor",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
# Custom CSS
# ─────────────────────────────────────────────
st.markdown("""
<style>
  [data-testid="metric-container"]{
    background:#16213e;border:1px solid #243060;
    border-radius:10px;padding:12px 16px;
  }
  [data-testid="stMetricValue"]{ color:#2ECC71 !important; }
  .approved{
    background:rgba(46,204,113,.15);border:1px solid #2ECC71;
    border-radius:10px;padding:18px;text-align:center;
    color:#2ECC71;font-size:1.3rem;font-weight:700;
  }
  .rejected{
    background:rgba(231,76,60,.15);border:1px solid #E74C3C;
    border-radius:10px;padding:18px;text-align:center;
    color:#E74C3C;font-size:1.3rem;font-weight:700;
  }
  .prob-text{ font-size:.9rem;font-weight:400;margin-top:6px; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# Load model artefacts (cached — loaded once)
# ─────────────────────────────────────────────
@st.cache_resource
def load_artefacts():
    with open("model.pkl",  "rb") as f: model  = pickle.load(f)
    with open("scaler.pkl", "rb") as f: scaler = pickle.load(f)
    with open("model_metadata.json") as f: meta = json.load(f)
    return model, scaler, meta

MODEL, SCALER, META = load_artefacts()
FEATURES = META["feature_names"]

# ─────────────────────────────────────────────
# Header
# ─────────────────────────────────────────────
st.title("🏦 Personal Loan Approval Predictor")
st.caption("Random Forest · Universal Bank Dataset · 5,000 Customers")
st.divider()

# ─────────────────────────────────────────────
# Model metrics banner
# ─────────────────────────────────────────────
m = META["metrics"]
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Accuracy",          f"{m['accuracy']*100:.1f}%")
c2.metric("Precision",         f"{m['precision']*100:.1f}%")
c3.metric("Recall",            f"{m['recall']*100:.1f}%")
c4.metric("Algorithm",         "Random Forest")
c5.metric("Train / Test Split","80 / 20")
st.divider()

# ─────────────────────────────────────────────
# Sidebar — input form
# ─────────────────────────────────────────────
st.sidebar.header("📋 Customer Information")
st.sidebar.caption("Fill in all fields, then click **Predict**.")

age        = st.sidebar.number_input("Age (years)",                      min_value=18,  max_value=100, value=35)
experience = st.sidebar.number_input("Experience (years)",               min_value=0,   max_value=50,  value=10)
income     = st.sidebar.number_input("Annual Income ($000s)",            min_value=0,   max_value=500, value=80)
family     = st.sidebar.selectbox(   "Family Size", options=[1, 2, 3, 4], index=1)
ccavg      = st.sidebar.number_input("Credit Card Avg Spend ($000s/mo)", min_value=0.0, max_value=20.0, value=2.5, step=0.1)
education  = st.sidebar.selectbox(   "Education Level", options=[1, 2, 3],
                                     format_func=lambda x: {1:"Undergrad", 2:"Graduate", 3:"Advanced/Professional"}[x])
mortgage   = st.sidebar.number_input("Mortgage Value ($000s)",           min_value=0,   max_value=700, value=0)
sec_acct   = st.sidebar.selectbox(   "Securities Account?", options=[0, 1], format_func=lambda x: "Yes" if x else "No")
cd_acct    = st.sidebar.selectbox(   "CD Account?",         options=[0, 1], format_func=lambda x: "Yes" if x else "No")
online     = st.sidebar.selectbox(   "Online Banking?",     options=[0, 1], format_func=lambda x: "Yes" if x else "No")
creditcard = st.sidebar.selectbox(   "Bank-issued Credit Card?", options=[0, 1], format_func=lambda x: "Yes" if x else "No")

predict_btn = st.sidebar.button("🔍 Predict Loan Approval", use_container_width=True, type="primary")

# ─────────────────────────────────────────────
# Prediction
# ─────────────────────────────────────────────
if predict_btn:
    input_df = pd.DataFrame(
        [[age, experience, income, family, ccavg,
          education, mortgage, sec_acct, cd_acct, online, creditcard]],
        columns=FEATURES
    )
    scaled     = SCALER.transform(input_df)
    prediction = int(MODEL.predict(scaled)[0])
    prob       = float(MODEL.predict_proba(scaled)[0][1])

    st.subheader("🎯 Prediction Result")
    if prediction == 1:
        st.markdown(f"""
        <div class="approved">
          ✅ &nbsp; LOAN APPROVED
          <div class="prob-text">Approval probability: <strong>{prob*100:.1f}%</strong></div>
        </div>""", unsafe_allow_html=True)
    else:
        st.markdown(f"""
        <div class="rejected">
          ❌ &nbsp; LOAN NOT APPROVED
          <div class="prob-text">Approval probability: <strong>{prob*100:.1f}%</strong></div>
        </div>""", unsafe_allow_html=True)

    st.progress(prob, text=f"Approval probability: {prob*100:.1f}%")
    st.divider()

# ─────────────────────────────────────────────
# Visualisations
# ─────────────────────────────────────────────
st.subheader("📊 Data Visualisations")

col_left, col_right = st.columns(2)

# ── Feature Importance ──
with col_left:
    st.markdown("**Feature Importances**")
    imp = META["feature_importances"]
    sorted_items = sorted(imp.items(), key=lambda x: x[1], reverse=True)
    labels, values = zip(*sorted_items)

    fig, ax = plt.subplots(figsize=(6, 4))
    fig.patch.set_facecolor("#16213e")
    ax.set_facecolor("#16213e")
    colors = plt.cm.RdYlGn(np.linspace(0.3, 0.85, len(labels)))
    bars = ax.barh(labels[::-1], values[::-1], color=colors[::-1], edgecolor="#1a1a2e")
    ax.bar_label(bars, fmt="%.3f", padding=3, fontsize=8, color="#e0e0e0")
    ax.set_xlabel("Importance Score", color="#a0a8b8", fontsize=9)
    ax.tick_params(colors="#e0e0e0", labelsize=8)
    for spine in ax.spines.values(): spine.set_edgecolor("#243060")
    ax.set_xlim(0, max(values) * 1.2)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

# ── Confusion Matrix ──
with col_right:
    st.markdown("**Confusion Matrix (Test Set)**")
    cm = np.array(META["confusion_matrix"])
    fig, ax = plt.subplots(figsize=(5, 4))
    fig.patch.set_facecolor("#16213e")
    ax.set_facecolor("#16213e")
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=["Not Approved", "Approved"],
        yticklabels=["Not Approved", "Approved"],
        linewidths=1, linecolor="#1a1a2e",
        cbar_kws={"shrink": 0.8}, ax=ax
    )
    ax.set_xlabel("Predicted", color="#a0a8b8", fontsize=9)
    ax.set_ylabel("Actual",    color="#a0a8b8", fontsize=9)
    ax.tick_params(colors="#e0e0e0", labelsize=8)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

# ── Loan Distribution ──
st.markdown("**Loan Approval Distribution**")
dist  = META["class_distribution"]
sizes = [dist.get(0, dist.get("0", 0)), dist.get(1, dist.get("1", 0))]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 3.5))
fig.patch.set_facecolor("#16213e")
for ax in (ax1, ax2): ax.set_facecolor("#16213e")

clrs = ["#E74C3C", "#2ECC71"]
wedges, texts, autotexts = ax1.pie(
    sizes, labels=["Not Approved", "Approved"], colors=clrs,
    autopct="%1.1f%%", startangle=140,
    wedgeprops=dict(edgecolor="#1a1a2e", linewidth=2),
    textprops={"color": "#e0e0e0"}
)
for at in autotexts: at.set_fontsize(10)
ax1.set_title("By Percentage", color="#e0e0e0", fontsize=10)

bars2 = ax2.bar(["Not Approved", "Approved"], sizes, color=clrs, edgecolor="#1a1a2e", width=0.45)
ax2.bar_label(bars2, padding=3, fontsize=10, color="#e0e0e0")
ax2.set_ylabel("Customers", color="#a0a8b8", fontsize=9)
ax2.set_title("By Count", color="#e0e0e0", fontsize=10)
ax2.tick_params(colors="#e0e0e0")
ax2.set_ylim(0, max(sizes) * 1.15)
for spine in ax2.spines.values(): spine.set_edgecolor("#243060")
fig.tight_layout()
st.pyplot(fig)
plt.close(fig)
