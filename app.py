"""
app.py
------
Streamlit dashboard for the AI Job Scam Detection System.

Run with:
    streamlit run app.py

Tabs:
  1. Check a Job Ad   - paste/upload a posting, get scam probability + reasons
  2. History           - browse logged checks from SQLite
  3. Model Performance - view saved training metrics
"""

import os

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from database import db
from prediction.scam_model import load_model_bundle, predict_scam_probability
from utils.helpers import VERDICT_COLORS, extract_text_from_upload, verdict_from_probability

st.set_page_config(page_title="Job Scam Detector", layout="wide", page_icon="🕵️")
db.init_db()

st.markdown(
    """
    <style>
    .verdict-banner {
        padding: 16px 22px; border-radius: 10px; font-size: 24px;
        font-weight: 700; color: white; text-align: center; margin-bottom: 12px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("🕵️ AI Job Scam Detection System")
st.caption("Paste or upload a job advertisement to check it for common scam patterns.")

tab_check, tab_history, tab_perf = st.tabs(["🔍 Check a Job Ad", "📜 History", "📊 Model Performance"])

# ============================================================ CHECK TAB
with tab_check:
    col_input, col_result = st.columns([1, 1])

    with col_input:
        st.subheader("Job Advertisement")
        input_mode = st.radio("Input method", ["Paste text", "Upload file (.txt / .pdf)"], horizontal=True)

        job_text = ""
        if input_mode == "Paste text":
            job_text = st.text_area("Paste the full job ad text here", height=280,
                                     placeholder="e.g. Urgent hiring! Work from home, earn $2000/week...")
        else:
            uploaded = st.file_uploader("Upload job ad", type=["txt", "pdf"])
            if uploaded is not None:
                try:
                    job_text = extract_text_from_upload(uploaded)
                    st.text_area("Extracted text", value=job_text, height=200)
                except Exception as e:
                    st.error(f"Could not extract text: {e}")

        title = st.text_input("Job title (optional)")
        company_name = st.text_input("Company name (optional)")
        contact_email = st.text_input("Contact email (optional)")

        analyze_button = st.button("🔎 Analyze", type="primary", use_container_width=True)

    with col_result:
        st.subheader("Result")
        if analyze_button:
            if not job_text.strip():
                st.warning("Please paste or upload job ad text first.")
            else:
                try:
                    bundle = load_model_bundle()
                except FileNotFoundError:
                    bundle = None

                if bundle is None:
                    st.warning(
                        "No trained model found yet. Run `python prediction/train.py` "
                        "first (see README)."
                    )
                else:
                    scam_prob, feat_values, reasons = predict_scam_probability(
                        bundle, job_text, company_name, contact_email
                    )
                    verdict = verdict_from_probability(scam_prob)
                    color = VERDICT_COLORS[verdict]

                    st.markdown(
                        f"<div class='verdict-banner' style='background:{color}'>"
                        f"{verdict} — {scam_prob*100:.1f}% Scam Probability</div>",
                        unsafe_allow_html=True,
                    )

                    fig = go.Figure(go.Indicator(
                        mode="gauge+number",
                        value=scam_prob * 100,
                        number={"suffix": "%"},
                        gauge={
                            "axis": {"range": [0, 100]},
                            "bar": {"color": color},
                            "steps": [
                                {"range": [0, 35], "color": "#dcfce7"},
                                {"range": [35, 65], "color": "#fef3c7"},
                                {"range": [65, 100], "color": "#fee2e2"},
                            ],
                        },
                        title={"text": "Scam Probability"},
                    ))
                    fig.update_layout(height=280, margin=dict(t=40, b=10))
                    st.plotly_chart(fig, use_container_width=True)

                    if reasons:
                        st.markdown("#### Why this verdict:")
                        for r in reasons:
                            st.markdown(f"- {r}")
                    else:
                        st.markdown("No specific red flags were detected by the rule-based checks; "
                                    "the model's wording-pattern analysis still contributed to the score above.")

                    with st.expander("Raw structured feature values"):
                        st.json(feat_values)

                    db.insert_check(
                        source="upload" if input_mode != "Paste text" else "paste",
                        title=title,
                        company_name=company_name,
                        contact_email=contact_email,
                        description=job_text,
                        scam_probability=scam_prob,
                        verdict=verdict,
                        reasons=reasons,
                    )
        else:
            st.info("Enter a job ad and click **Analyze** to see the result here.")

# ============================================================ HISTORY TAB
with tab_history:
    st.subheader("Checked Job Ads")
    col_f1, col_f2 = st.columns(2)
    with col_f1:
        verdict_filter = st.selectbox(
            "Filter by verdict",
            ["All", "Likely Legitimate", "Uncertain / Review Carefully", "Likely Scam"],
        )
    with col_f2:
        limit = st.number_input("Max rows", min_value=10, max_value=5000, value=200, step=10)

    rows = db.fetch_checks(verdict=None if verdict_filter == "All" else verdict_filter, limit=int(limit))
    if rows:
        df = pd.DataFrame([dict(r) for r in rows])
        st.dataframe(df, use_container_width=True, height=350)

        col_a, col_b = st.columns(2)
        with col_a:
            fig = px.histogram(df, x="verdict", color="verdict",
                                color_discrete_map=VERDICT_COLORS, title="Checks by Verdict")
            st.plotly_chart(fig, use_container_width=True)
        with col_b:
            fig2 = px.histogram(df, x="scam_probability", nbins=20, title="Scam Probability Distribution")
            st.plotly_chart(fig2, use_container_width=True)
    else:
        st.info("No checks logged yet. Analyze a job ad in the first tab.")

    if st.button("🗑 Clear all logged data"):
        db.clear_all_data()
        st.success("Cleared. Refresh the page.")

# ============================================================ MODEL PERFORMANCE TAB
with tab_perf:
    st.subheader("Trained Model Performance")
    try:
        bundle = load_model_bundle()
        metrics = bundle.metrics
        st.markdown(f"**Selected model:** `{bundle.model_name}`  |  "
                    f"**Dataset:** {metrics.get('dataset_source', 'unknown')}")

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Accuracy", f"{metrics.get('accuracy', 0):.3f}")
        c2.metric("Precision", f"{metrics.get('precision', 0):.3f}")
        c3.metric("Recall", f"{metrics.get('recall', 0):.3f}")
        c4.metric("F1-score", f"{metrics.get('f1', 0):.3f}")

        if metrics.get("roc_auc"):
            st.metric("ROC-AUC", f"{float(metrics['roc_auc']):.3f}")

        st.markdown("#### Confusion Matrix")
        cm = metrics.get("confusion_matrix", [])
        if cm:
            fig = go.Figure(data=go.Heatmap(
                z=cm, x=["Predicted Legit", "Predicted Scam"], y=["Actual Legit", "Actual Scam"],
                colorscale="Reds", showscale=True,
            ))
            st.plotly_chart(fig, use_container_width=True)

        st.markdown("#### Model Comparison")
        comparison = metrics.get("all_model_comparison", {})
        if comparison:
            comp_df = pd.DataFrame(comparison).T.reset_index().rename(columns={"index": "model"})
            fig2 = px.bar(comp_df, x="model", y=["accuracy", "f1"], barmode="group")
            st.plotly_chart(fig2, use_container_width=True)

        with st.expander("Full classification report"):
            st.json(metrics.get("classification_report", {}))

    except FileNotFoundError:
        st.warning(
            "No trained model found. From the project root, run:\n\n"
            "```\npython prediction/train.py\n```\n\n"
            "This trains on a synthetic development dataset by default. "
            "For real results, download the EMSCAD dataset from Kaggle "
            "('Real or Fake Job Postings') and see `datasets/generate_dataset.py`."
        )
