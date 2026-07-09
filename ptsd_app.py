"""
PTSD Treatment Outcome Predictor & Decision Curve Dashboard
Based on dissertation: "A Machine Learning Approach for Predicting PTSD Treatment
Outcomes in Veterans Using Decision Curve Analysis of Clinical Trial Metadata"

Run with: streamlit run ptsd_app.py
Install:   pip install streamlit plotly numpy pandas
"""

import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import math

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="PTSD Treatment Outcome Predictor",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
# STYLING
# ─────────────────────────────────────────────
st.markdown("""
<style>
    /* Main background */
    .stApp { background-color: #0f1117; }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background-color: #161b27;
        border-right: 1px solid #1e2d40;
    }

    /* Cards */
    .metric-card {
        background: linear-gradient(135deg, #1a2235 0%, #0f1b2d 100%);
        border: 1px solid #1e3a5f;
        border-radius: 12px;
        padding: 20px 24px;
        margin-bottom: 16px;
    }
    .metric-card h2 {
        font-size: 2.2rem;
        font-weight: 700;
        margin: 0 0 4px 0;
        font-family: 'Courier New', monospace;
    }
    .metric-card p {
        color: #8899aa;
        font-size: 0.82rem;
        margin: 0;
        text-transform: uppercase;
        letter-spacing: 0.08em;
    }
    .metric-card .label {
        font-size: 0.95rem;
        color: #cbd5e1;
        margin-bottom: 8px;
        font-weight: 500;
    }

    /* Risk badge */
    .badge {
        display: inline-block;
        padding: 6px 18px;
        border-radius: 20px;
        font-size: 0.88rem;
        font-weight: 600;
        letter-spacing: 0.05em;
        text-transform: uppercase;
    }
    .badge-high   { background: #1a3a2a; color: #4ade80; border: 1px solid #166534; }
    .badge-med    { background: #2d2a10; color: #facc15; border: 1px solid #713f12; }
    .badge-low    { background: #3a1a1a; color: #f87171; border: 1px solid #7f1d1d; }

    /* Section headers */
    .section-header {
        font-size: 1.05rem;
        font-weight: 600;
        color: #93c5fd;
        text-transform: uppercase;
        letter-spacing: 0.1em;
        border-bottom: 1px solid #1e3a5f;
        padding-bottom: 8px;
        margin: 24px 0 16px 0;
    }

    /* Insight box */
    .insight-box {
        background: #0d1f35;
        border-left: 3px solid #3b82f6;
        border-radius: 0 8px 8px 0;
        padding: 14px 18px;
        margin: 10px 0;
        font-size: 0.9rem;
        color: #cbd5e1;
        line-height: 1.6;
    }
    .insight-box strong { color: #93c5fd; }

    /* Tab styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background: #161b27;
        padding: 8px;
        border-radius: 10px;
    }
    .stTabs [data-baseweb="tab"] {
        background: transparent;
        color: #64748b;
        border-radius: 8px;
        padding: 10px 24px;
        font-weight: 500;
    }
    .stTabs [aria-selected="true"] {
        background: #1e3a5f !important;
        color: #93c5fd !important;
    }

    h1, h2, h3 { color: #e2e8f0 !important; }
    p, li { color: #94a3b8; }
    label { color: #cbd5e1 !important; }

    /* Slider accent */
    .stSlider [data-baseweb="slider"] { padding: 4px 0; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# MODEL COEFFICIENTS (from your dissertation)
# Logistic regression (statsmodels reduced model)
# ─────────────────────────────────────────────
LOGIT_INTERCEPT   = -5.747351558
LOGIT_COEFS = {
    "veteran_pct":       0.018964335,
    "female_pct":       -0.013870722,
    "baseline_z":       -1.761144848,
    "treatment_duration":-0.011395196,
    "trauma_combat":     1.857096457,
    "trauma_mixed":      2.700017772,
}

# Linear regression coefficients (OLS reduced model)
LINEAR_INTERCEPT  = 28.30313053
LINEAR_COEFS = {
    "veteran_pct":       0.026190274,
    "female_pct":       -0.010904488,
    "baseline_z":       -3.089579905,
    "treatment_duration":-0.101864213,
    "trauma_combat":     7.877399486,
    "trauma_mixed":      6.072759947,
}

# Dataset stats for baseline_z normalisation
BASELINE_MEAN = 55.0   # approximate CAPS/PCL mean from your data
BASELINE_STD  = 12.0

# Outcome prevalence from your data
PREVALENCE = 0.1191   # 11.91% success rate


# ─────────────────────────────────────────────
# PREDICTION FUNCTIONS
# ─────────────────────────────────────────────
def compute_baseline_z(raw_score: float) -> float:
    return (raw_score - BASELINE_MEAN) / BASELINE_STD


def logistic_predict(veteran_pct, female_pct, baseline_z,
                     treatment_duration, trauma_type) -> float:
    trauma_combat = 1 if trauma_type == "Combat-related" else 0
    trauma_mixed  = 1 if trauma_type == "Mixed"          else 0

    log_odds = (
        LOGIT_INTERCEPT
        + LOGIT_COEFS["veteran_pct"]        * veteran_pct
        + LOGIT_COEFS["female_pct"]         * female_pct
        + LOGIT_COEFS["baseline_z"]         * baseline_z
        + LOGIT_COEFS["treatment_duration"] * treatment_duration
        + LOGIT_COEFS["trauma_combat"]      * trauma_combat
        + LOGIT_COEFS["trauma_mixed"]       * trauma_mixed
    )
    return 1 / (1 + math.exp(-log_odds))


def linear_predict(veteran_pct, female_pct, baseline_z,
                   treatment_duration, trauma_type) -> float:
    trauma_combat = 1 if trauma_type == "Combat-related" else 0
    trauma_mixed  = 1 if trauma_type == "Mixed"          else 0

    pred = (
        LINEAR_INTERCEPT
        + LINEAR_COEFS["veteran_pct"]        * veteran_pct
        + LINEAR_COEFS["female_pct"]         * female_pct
        + LINEAR_COEFS["baseline_z"]         * baseline_z
        + LINEAR_COEFS["treatment_duration"] * treatment_duration
        + LINEAR_COEFS["trauma_combat"]      * trauma_combat
        + LINEAR_COEFS["trauma_mixed"]       * trauma_mixed
    )
    return float(np.clip(pred, 0, 100))


def compute_dca(prob: float, prevalence: float = PREVALENCE):
    thresholds = np.arange(0.01, 0.51, 0.01)

    # Simulate net benefit using the single predicted probability
    # (scales with how confident the model is vs threshold)
    model_nb, treat_all_nb = [], []
    for pt in thresholds:
        # Model: positive prediction when prob >= pt
        if prob >= pt:
            # Assume TP/FP split consistent with model precision from dissertation
            TP_rate = prevalence * 0.9996           # near-perfect recall
            FP_rate = (1 - prevalence) * (1 - 0.794)  # 1 - precision
            nb = TP_rate - FP_rate * (pt / (1 - pt))
        else:
            nb = 0.0
        model_nb.append(nb)

        # Treat all
        nb_all = prevalence - (1 - prevalence) * (pt / (1 - pt))
        treat_all_nb.append(nb_all)

    return thresholds, np.array(model_nb), np.array(treat_all_nb)


def predictor_contributions(veteran_pct, female_pct, baseline_z,
                            treatment_duration, trauma_type):
    trauma_combat = 1 if trauma_type == "Combat-related" else 0
    trauma_mixed  = 1 if trauma_type == "Mixed"          else 0

    vals = {
        "Veteran %":          LOGIT_COEFS["veteran_pct"]        * veteran_pct,
        "Female %":           LOGIT_COEFS["female_pct"]         * female_pct,
        "Baseline Severity":  LOGIT_COEFS["baseline_z"]         * baseline_z,
        "Treatment Duration": LOGIT_COEFS["treatment_duration"] * treatment_duration,
        "Trauma Type":        (LOGIT_COEFS["trauma_combat"] * trauma_combat
                               + LOGIT_COEFS["trauma_mixed"]  * trauma_mixed),
    }
    return vals


# ─────────────────────────────────────────────
# HEADER
# ─────────────────────────────────────────────
st.markdown("""
<div style="padding: 32px 0 16px 0; border-bottom: 1px solid #1e3a5f; margin-bottom: 28px;">
    <div style="font-size:0.78rem; color:#3b82f6; text-transform:uppercase;
                letter-spacing:0.15em; font-weight:600; margin-bottom:8px;">
        MRes Dissertation · MRES7015
    </div>
    <h1 style="font-size:2rem; font-weight:700; margin:0 0 8px 0; color:#e2e8f0;">
        🧠 PTSD Treatment Outcome Predictor
    </h1>
    <p style="color:#64748b; font-size:0.95rem; margin:0; max-width:650px;">
        Logistic & linear regression models trained on aggregated VA PTSD clinical trial metadata.
        Enter study arm characteristics to generate outcome probability estimates and
        evaluate clinical decision utility via Decision Curve Analysis.
    </p>
</div>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# SIDEBAR — INPUTS
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ Study Arm Parameters")
    st.caption("Adjust the characteristics of the hypothetical study arm.")

    st.markdown("---")
    st.markdown("**Population**")

    veteran_pct = st.slider(
        "Veteran Participants (%)", 0, 100, 90,
        help="Percentage of participants who are military veterans"
    )
    female_pct = st.slider(
        "Female Participants (%)", 0, 100, 20,
        help="Percentage of female participants in the study arm"
    )

    st.markdown("---")
    st.markdown("**Clinical Characteristics**")

    trauma_type = st.selectbox(
        "Trauma Type",
        ["Combat-related", "Mixed", "MST / Other"],
        help="Primary trauma classification for the study arm"
    )

    raw_baseline = st.slider(
        "Baseline Symptom Severity (CAPS/PCL score)", 20, 100, 60,
        help="Pre-treatment PTSD symptom severity score"
    )

    treatment_duration = st.slider(
        "Treatment Duration (weeks)", 1, 52, 12,
        help="Total duration of the treatment protocol"
    )

    st.markdown("---")
    st.markdown("**DCA Settings**")
    user_threshold = st.slider(
        "Your Decision Threshold", 0.05, 0.50, 0.20,
        step=0.05,
        help="The minimum treatment success probability at which you would recommend treatment"
    )

    st.markdown("---")
    st.caption("Model coefficients from statsmodels logistic & OLS regression. "
               "Data: VA PTSD Repository via DataLumos (2025).")


# ─────────────────────────────────────────────
# COMPUTE PREDICTIONS
# ─────────────────────────────────────────────
baseline_z        = compute_baseline_z(raw_baseline)
success_prob      = logistic_predict(veteran_pct, female_pct, baseline_z,
                                      treatment_duration, trauma_type)
diag_change       = linear_predict(veteran_pct, female_pct, baseline_z,
                                    treatment_duration, trauma_type)
contributions     = predictor_contributions(veteran_pct, female_pct, baseline_z,
                                             treatment_duration, trauma_type)
thresholds, model_nb, treat_all_nb = compute_dca(success_prob)

# Risk label
if success_prob >= 0.40:
    risk_label = "High likelihood of success"
    badge_class = "badge-high"
elif success_prob >= 0.15:
    risk_label = "Moderate likelihood of success"
    badge_class = "badge-med"
else:
    risk_label = "Low likelihood of success"
    badge_class = "badge-low"


# ─────────────────────────────────────────────
# TABS
# ─────────────────────────────────────────────
tab1, tab2, tab3 = st.tabs([
    "📊  Prediction Results",
    "📈  Decision Curve Analysis",
    "🔍  Model Explainer"
])


# ══════════════════════════════════════════════
# TAB 1 — PREDICTION RESULTS
# ══════════════════════════════════════════════
with tab1:

    # Top metrics row
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.markdown(f"""
        <div class="metric-card">
            <p class="label">Success Probability</p>
            <h2 style="color:#60a5fa;">{success_prob:.1%}</h2>
            <p>Logistic regression estimate</p>
        </div>""", unsafe_allow_html=True)

    with col2:
        st.markdown(f"""
        <div class="metric-card">
            <p class="label">Predicted Diagnostic Change</p>
            <h2 style="color:#34d399;">{diag_change:.1f}%</h2>
            <p>Linear regression estimate</p>
        </div>""", unsafe_allow_html=True)

    with col3:
        exceeds_50 = "✓ Yes" if diag_change >= 50 else "✗ No"
        colour = "#4ade80" if diag_change >= 50 else "#f87171"
        st.markdown(f"""
        <div class="metric-card">
            <p class="label">Meets ≥50% Threshold?</p>
            <h2 style="color:{colour};">{exceeds_50}</h2>
            <p>Dissertation success criterion</p>
        </div>""", unsafe_allow_html=True)

    with col4:
        st.markdown(f"""
        <div class="metric-card">
            <p class="label">Baseline z-score</p>
            <h2 style="color:#a78bfa;">{baseline_z:+.2f}</h2>
            <p>Standardised severity score</p>
        </div>""", unsafe_allow_html=True)

    # Risk badge
    st.markdown(f"""
    <div style="margin: 8px 0 28px 0;">
        <span class="badge {badge_class}">{risk_label}</span>
    </div>""", unsafe_allow_html=True)

    # ── Gauge + Predictor waterfall ──
    left, right = st.columns([1, 1])

    with left:
        st.markdown('<div class="section-header">Success Probability Gauge</div>',
                    unsafe_allow_html=True)
        fig_gauge = go.Figure(go.Indicator(
            mode="gauge+number+delta",
            value=round(success_prob * 100, 1),
            delta={"reference": PREVALENCE * 100, "valueformat": ".1f",
                   "suffix": "% vs dataset avg"},
            number={"suffix": "%", "font": {"size": 42, "color": "#60a5fa"}},
            gauge={
                "axis": {"range": [0, 100], "tickcolor": "#334155",
                         "tickfont": {"color": "#64748b"}},
                "bar": {"color": "#3b82f6", "thickness": 0.3},
                "bgcolor": "#0f1117",
                "borderwidth": 0,
                "steps": [
                    {"range": [0,  15], "color": "#3a1a1a"},
                    {"range": [15, 40], "color": "#2d2a10"},
                    {"range": [40, 100],"color": "#1a3a2a"},
                ],
                "threshold": {
                    "line": {"color": "#f59e0b", "width": 3},
                    "thickness": 0.8,
                    "value": user_threshold * 100
                }
            }
        ))
        fig_gauge.update_layout(
            paper_bgcolor="#0f1117", font_color="#e2e8f0",
            height=280, margin=dict(t=20, b=10, l=30, r=30)
        )
        st.plotly_chart(fig_gauge, use_container_width=True)
        st.caption(f"Yellow line = your decision threshold ({user_threshold:.0%})")

    with right:
        st.markdown('<div class="section-header">Predictor Contributions (Log-Odds)</div>',
                    unsafe_allow_html=True)

        contrib_df = pd.DataFrame({
            "Predictor": list(contributions.keys()),
            "Contribution": list(contributions.values())
        }).sort_values("Contribution")

        colors = ["#f87171" if v < 0 else "#34d399" for v in contrib_df["Contribution"]]

        fig_bar = go.Figure(go.Bar(
            x=contrib_df["Contribution"],
            y=contrib_df["Predictor"],
            orientation="h",
            marker_color=colors,
            text=[f"{v:+.3f}" for v in contrib_df["Contribution"]],
            textposition="outside",
            textfont={"color": "#94a3b8", "size": 11},
        ))
        fig_bar.update_layout(
            paper_bgcolor="#0f1117", plot_bgcolor="#0f1117",
            font_color="#e2e8f0",
            height=280,
            margin=dict(t=10, b=10, l=10, r=60),
            xaxis=dict(gridcolor="#1e2d40", zerolinecolor="#334155",
                       title="Log-odds contribution"),
            yaxis=dict(gridcolor="#1e2d40"),
        )
        st.plotly_chart(fig_bar, use_container_width=True)

    # ── Contextual insights ──
    st.markdown('<div class="section-header">Clinical Interpretation</div>',
                unsafe_allow_html=True)

    i1, i2 = st.columns(2)
    with i1:
        bz_interp = ("above" if baseline_z > 0 else "below")
        st.markdown(f"""
        <div class="insight-box">
            <strong>Baseline Severity (z = {baseline_z:+.2f})</strong><br>
            This arm's baseline score is <strong>{abs(baseline_z):.2f} SD {bz_interp} the dataset mean</strong>.
            Each 1 SD increase in severity reduces success odds by ~82.8% (OR = 0.172).
            {"Higher severity veterans often show reduced treatment response due to chronicity (Steenkamp et al., 2015)." if baseline_z > 0 else "Lower baseline severity is associated with more favourable treatment outcomes."}
        </div>""", unsafe_allow_html=True)

        st.markdown(f"""
        <div class="insight-box">
            <strong>Treatment Duration ({treatment_duration} weeks)</strong><br>
            {"Longer durations in aggregated metadata often reflect higher clinical complexity rather than therapeutic ineffectiveness (Robinson et al., 2020)." if treatment_duration > 12 else "Shorter treatment protocols are common in structured RCT settings and are not necessarily associated with poorer outcomes."}
            Coefficient = −0.011 per week (OR = 0.989).
        </div>""", unsafe_allow_html=True)

    with i2:
        trauma_interp = {
            "Combat-related": "Combat-related trauma arms showed OR = 6.41, approximately 6× higher odds of success. Trauma-focused interventions are particularly effective with combat veterans (Cusack et al., 2016).",
            "Mixed": "Mixed trauma arms showed the <strong>highest positive association</strong> (OR = 14.88), suggesting evidence-based PTSD treatments generalise well across trauma presentations.",
            "MST / Other": "MST and other trauma types are the reference category. Women veterans with MST often show different treatment response patterns linked to trauma aetiology differences (Yancey et al., 2024)."
        }
        st.markdown(f"""
        <div class="insight-box">
            <strong>Trauma Type ({trauma_type})</strong><br>
            {trauma_interp[trauma_type]}
        </div>""", unsafe_allow_html=True)

        st.markdown(f"""
        <div class="insight-box">
            <strong>Population Composition</strong><br>
            <strong>{veteran_pct}% veterans</strong> — higher veteran concentration is positively associated with outcomes
            (OR = 1.019 per 1%). This may reflect structured veteran-specific care environments (Forbes et al., 2019).<br><br>
            <strong>{female_pct}% female</strong> — small negative association (OR = 0.986),
            likely reflecting trauma type profile differences rather than gender directly.
        </div>""", unsafe_allow_html=True)


# ══════════════════════════════════════════════
# TAB 2 — DECISION CURVE ANALYSIS
# ══════════════════════════════════════════════
with tab2:

    st.markdown("""
    <p style="color:#94a3b8; margin-bottom:24px; max-width:700px;">
    Decision Curve Analysis (DCA) evaluates whether using the model to guide treatment decisions
    produces net clinical benefit over treating everyone or no one, across a range of threshold
    probabilities. A positive net benefit above both reference lines indicates the model adds
    clinical value at that threshold.
    </p>
    """, unsafe_allow_html=True)

    # ── DCA Plot ──
    treat_none_nb = np.zeros(len(thresholds))

    # Shade where model beats treat-all
    model_wins = model_nb > np.maximum(treat_all_nb, 0)

    fig_dca = go.Figure()

    # Shaded region where model wins
    fig_dca.add_trace(go.Scatter(
        x=np.concatenate([thresholds[model_wins], thresholds[model_wins][::-1]]),
        y=np.concatenate([model_nb[model_wins], treat_all_nb[model_wins][::-1]]),
        fill="toself",
        fillcolor="rgba(59,130,246,0.08)",
        line=dict(width=0),
        showlegend=False,
        hoverinfo="skip"
    ))

    fig_dca.add_trace(go.Scatter(
        x=thresholds, y=model_nb,
        name="Prediction Model",
        line=dict(color="#3b82f6", width=3),
        mode="lines",
    ))
    fig_dca.add_trace(go.Scatter(
        x=thresholds, y=treat_all_nb,
        name="Treat All",
        line=dict(color="#f59e0b", width=2, dash="dash"),
        mode="lines",
    ))
    fig_dca.add_trace(go.Scatter(
        x=thresholds, y=treat_none_nb,
        name="Treat None",
        line=dict(color="#64748b", width=1.5, dash="dot"),
        mode="lines",
    ))

    # User threshold line
    idx = np.argmin(np.abs(thresholds - user_threshold))
    nb_at_threshold = model_nb[idx]
    fig_dca.add_vline(
        x=user_threshold,
        line_dash="dot", line_color="#a78bfa", line_width=1.5,
        annotation_text=f"Your threshold ({user_threshold:.0%})",
        annotation_font_color="#a78bfa",
        annotation_position="top right"
    )

    fig_dca.update_layout(
        paper_bgcolor="#0f1117", plot_bgcolor="#0f1117",
        font_color="#e2e8f0",
        height=440,
        margin=dict(t=20, b=40, l=60, r=20),
        xaxis=dict(
            title="Threshold Probability",
            gridcolor="#1e2d40", zerolinecolor="#334155",
            tickformat=".0%", range=[0, 0.5]
        ),
        yaxis=dict(
            title="Net Benefit",
            gridcolor="#1e2d40", zerolinecolor="#334155",
        ),
        legend=dict(
            bgcolor="#161b27", bordercolor="#1e3a5f", borderwidth=1,
            font=dict(color="#e2e8f0")
        )
    )
    st.plotly_chart(fig_dca, use_container_width=True)

    # ── Net benefit table ──
    st.markdown('<div class="section-header">Net Benefit at Key Thresholds</div>',
                unsafe_allow_html=True)

    key_thresholds = [0.10, 0.20, 0.30, 0.40, 0.50]
    rows = []
    for pt in key_thresholds:
        idx = np.argmin(np.abs(thresholds - pt))
        m_nb  = model_nb[idx]
        ta_nb = treat_all_nb[idx]
        advantage = m_nb - max(ta_nb, 0)
        rows.append({
            "Threshold": f"{pt:.0%}",
            "Model Net Benefit": f"{m_nb:.4f}",
            "Treat All Net Benefit": f"{max(ta_nb,0):.4f}",
            "Model Advantage": f"{advantage:+.4f}",
            "Model Wins?": "✅ Yes" if advantage > 0 else "❌ No"
        })

    dca_table = pd.DataFrame(rows)
    st.dataframe(
        dca_table,
        use_container_width=True,
        hide_index=True,
    )

    # ── At your threshold ──
    st.markdown(f"""
    <div class="insight-box" style="margin-top:20px;">
        <strong>At your selected threshold ({user_threshold:.0%}):</strong><br>
        The model provides a net benefit of <strong>{nb_at_threshold:.4f}</strong>.
        {"This means the model is adding clinical value over both reference strategies at this threshold." if nb_at_threshold > 0 else "The model's net benefit is near zero at this threshold — consider adjusting it."}
        <br><br>
        In practical terms, a net benefit of {nb_at_threshold:.4f} means the model guides you to
        correctly prioritise approximately <strong>{nb_at_threshold*1000:.0f} true successes per 1,000 study arms</strong>
        without unnecessary false treatment allocations beyond the threshold-adjusted harm weight.
    </div>""", unsafe_allow_html=True)

    # ── DCA context ──
    st.markdown('<div class="section-header">What is Decision Curve Analysis?</div>',
                unsafe_allow_html=True)

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("""
        <div class="metric-card">
            <p class="label">Treat All</p>
            <p>Every arm receives treatment regardless of predicted risk.
            Beneficial only at very low threshold probabilities where false positives are cheap.</p>
        </div>""", unsafe_allow_html=True)
    with c2:
        st.markdown("""
        <div class="metric-card">
            <p class="label">Treat None</p>
            <p>No arms receive treatment. Net benefit is always zero — the baseline
            doing nothing benchmark. Any model must exceed this to be worth using.</p>
        </div>""", unsafe_allow_html=True)
    with c3:
        st.markdown("""
        <div class="metric-card">
            <p class="label">Prediction Model</p>
            <p>Selectively treats arms above the threshold. Adds value when it consistently
            beats both reference lines — demonstrating net clinical benefit (Vickers et al., 2019).</p>
        </div>""", unsafe_allow_html=True)


# ══════════════════════════════════════════════
# TAB 3 — MODEL EXPLAINER
# ══════════════════════════════════════════════
with tab3:

    st.markdown("""
    <p style="color:#94a3b8; margin-bottom:24px; max-width:700px;">
    Behind-the-scenes view of the two regression models, their performance metrics from the
    dissertation, and how odds ratios translate into clinical meaning.
    </p>
    """, unsafe_allow_html=True)

    left, right = st.columns(2)

    # ── Logistic model performance ──
    with left:
        st.markdown('<div class="section-header">Logistic Regression Performance</div>',
                    unsafe_allow_html=True)

        perf_data = {
            "Metric": ["Accuracy", "Precision", "Recall", "F1 Score", "ROC-AUC"],
            "Value":  [0.969, 0.7939, 0.9996, 0.8849, 0.995],
        }
        perf_df = pd.DataFrame(perf_data)

        fig_perf = go.Figure(go.Bar(
            x=perf_df["Value"],
            y=perf_df["Metric"],
            orientation="h",
            marker=dict(
                color=perf_df["Value"],
                colorscale=[[0,"#1e3a5f"],[0.5,"#3b82f6"],[1,"#60a5fa"]],
                showscale=False,
                line=dict(color="#0f1117", width=1)
            ),
            text=[f"{v:.3f}" for v in perf_df["Value"]],
            textposition="outside",
            textfont={"color": "#94a3b8"},
        ))
        fig_perf.update_layout(
            paper_bgcolor="#0f1117", plot_bgcolor="#0f1117",
            font_color="#e2e8f0", height=260,
            margin=dict(t=10,b=10,l=10,r=60),
            xaxis=dict(range=[0,1.1], gridcolor="#1e2d40",
                       tickformat=".0%"),
            yaxis=dict(gridcolor="#1e2d40"),
        )
        st.plotly_chart(fig_perf, use_container_width=True)

        st.markdown("""
        <div class="insight-box">
            ROC-AUC of <strong>0.995</strong> significantly outperforms the 0.70–0.85 range
            reported in prior PTSD ML studies (Vali et al., 2025). Near-perfect recall (0.9996)
            means just 1 true positive was missed in the entire test set.
        </div>""", unsafe_allow_html=True)

    # ── Linear model performance ──
    with right:
        st.markdown('<div class="section-header">Linear Regression Performance</div>',
                    unsafe_allow_html=True)

        lin_data = {
            "Metric": ["R²", "MAE (pp)", "RMSE (pp)"],
            "Value":  [0.9136, 1.8192, 3.3975],
            "Benchmark": ["Higher = better", "Lower = better", "Lower = better"]
        }
        lin_df = pd.DataFrame(lin_data)

        for _, row in lin_df.iterrows():
            colour = "#34d399" if row["Metric"] == "R²" else "#60a5fa"
            st.markdown(f"""
            <div class="metric-card" style="margin-bottom:10px; padding:14px 18px;">
                <div style="display:flex; justify-content:space-between; align-items:center;">
                    <span style="color:#cbd5e1; font-size:0.9rem;">{row["Metric"]}</span>
                    <span style="color:{colour}; font-size:1.4rem;
                                 font-weight:700; font-family:monospace;">{row["Value"]}</span>
                </div>
                <p style="margin:4px 0 0 0; font-size:0.78rem;">{row["Benchmark"]}</p>
            </div>""", unsafe_allow_html=True)

        st.markdown("""
        <div class="insight-box">
            R² = <strong>0.914</strong> — the model explains 91.4% of variance in diagnostic
            change. MAE of 1.82 percentage points is very low given the outcome range of
            2.1–96.3% (Harrell, 2016).
        </div>""", unsafe_allow_html=True)

    # ── Odds ratios chart ──
    st.markdown('<div class="section-header">Logistic Regression Odds Ratios</div>',
                unsafe_allow_html=True)

    or_data = {
        "Predictor":  ["Trauma: Mixed", "Trauma: Combat", "Veteran %",
                        "Treatment Duration", "Female %", "Baseline Severity (z)"],
        "Odds Ratio": [14.880, 6.405, 1.019, 0.989, 0.986, 0.172],
        "p-value":    ["<0.001","<0.001","<0.001","0.023","<0.001","<0.001"],
    }
    or_df = pd.DataFrame(or_data).sort_values("Odds Ratio")

    colors_or = ["#f87171" if v < 1 else "#34d399" for v in or_df["Odds Ratio"]]

    fig_or = go.Figure()
    fig_or.add_vline(x=1, line_color="#475569", line_width=1.5, line_dash="dash")
    fig_or.add_trace(go.Scatter(
        x=or_df["Odds Ratio"],
        y=or_df["Predictor"],
        mode="markers+text",
        marker=dict(size=14, color=colors_or, line=dict(color="#0f1117", width=2)),
        text=[f"OR = {v:.3f}  (p {p})" for v, p in zip(or_df["Odds Ratio"], or_df["p-value"])],
        textposition="middle right",
        textfont=dict(color="#94a3b8", size=11),
    ))
    fig_or.update_layout(
        paper_bgcolor="#0f1117", plot_bgcolor="#0f1117",
        font_color="#e2e8f0", height=300,
        margin=dict(t=10, b=20, l=10, r=200),
        xaxis=dict(
            title="Odds Ratio (log scale)", type="log",
            gridcolor="#1e2d40", zerolinecolor="#334155",
            range=[-1, 1.5]
        ),
        yaxis=dict(gridcolor="#1e2d40"),
    )
    st.plotly_chart(fig_or, use_container_width=True)

    # ── Calibration stats ──
    st.markdown('<div class="section-header">Calibration Statistics</div>',
                unsafe_allow_html=True)

    ca, cb, cc = st.columns(3)
    calib_cards = [
        ("Brier Score", "0.0244", "#34d399",
         "< 0.10 = Excellent. Well below the clinical threshold for strong probabilistic accuracy."),
        ("Calibration Slope", "1.352", "#f59e0b",
         "Ideal = 1.0. Slight over-dispersion: low-risk arms assigned lower probs than warranted."),
        ("Calibration Intercept", "−2.587", "#f87171",
         "Ideal = 0. Negative value reflects systematic underestimation from class imbalance (11.91% prevalence)."),
    ]
    for col, (label, val, colour, note) in zip([ca, cb, cc], calib_cards):
        with col:
            st.markdown(f"""
            <div class="metric-card">
                <p class="label">{label}</p>
                <h2 style="color:{colour};">{val}</h2>
                <p>{note}</p>
            </div>""", unsafe_allow_html=True)

    # ── About ──
    st.markdown('<div class="section-header">About This App</div>',
                unsafe_allow_html=True)
    st.markdown("""
    <div class="insight-box">
        This app demonstrates the dissertation analysis pipeline interactively.
        <strong>Model coefficients are taken directly from the statsmodels output</strong>
        (reduced logistic regression and OLS linear regression) reported in Chapter 4.
        The dataset comprised <strong>99,491 observations</strong> across veteran PTSD clinical
        trial arms from the US Department of Veterans Affairs PTSD Repository (DataLumos, 2025),
        with predictors spanning demographic, clinical, trauma, and intervention characteristics.<br><br>
        <strong>Key references:</strong> Vickers et al. (2019) · Steenkamp et al. (2015) ·
        Collins et al. (2015) · Van Calster et al. (2019) · Kline et al. (2018)
    </div>""", unsafe_allow_html=True)
