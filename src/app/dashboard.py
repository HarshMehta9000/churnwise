"""Churnwise — Streamlit dashboard.

Dark, minimalist, spacious. Four panels stitched together:

    1. Churn probability + headline verdict
    2. SHAP waterfall — why the model decided what it did
    3. Retention ROI — expected save value and contact recommendation
    4. What-if levers — probability delta per intervention
    5. Customers like this one — case-based reasoning

Layout is column-heavy rather than tab-heavy so the story reads top-to-bottom.
"""
from __future__ import annotations

import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import streamlit as st
import xgboost as xgb

from src.retention.roi import score_single
from src.retention.whatif import LEVERS, simulate
from src.similarity.neighbor_index import load_index
from src.utils.config import ECON, PATHS
from src.utils.features import BINARY, FEATURES, NUMERIC, pretty

# ---------------------------------------------------------------------------
# Page + theme
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Churnwise",
    page_icon="◐",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS. Apple-ish: deep neutral background, single accent, generous
# spacing, SF-adjacent system font stack, no gradients, restrained borders.
st.markdown(
    """
<style>
  :root {
    --bg: #0b0d10;
    --surface: #14171c;
    --surface-2: #1a1e24;
    --text: #ececec;
    --muted: #8b93a1;
    --accent: #5eead4;
    --danger: #ff6b6b;
    --good: #7ee787;
    --border: #232831;
  }

  html, body, [class*="css"]  {
    font-family: -apple-system, BlinkMacSystemFont, "SF Pro Text",
                 "Helvetica Neue", Arial, sans-serif !important;
    -webkit-font-smoothing: antialiased;
    letter-spacing: -0.01em;
  }

  .stApp { background: var(--bg); color: var(--text); }

  /* Hide Streamlit chrome for a cleaner canvas */
  #MainMenu, footer, header { visibility: hidden; }
  .block-container { padding-top: 2.5rem; padding-bottom: 5rem; max-width: 1280px; }

  /* Sidebar */
  section[data-testid="stSidebar"] {
    background: var(--surface);
    border-right: 1px solid var(--border);
  }
  section[data-testid="stSidebar"] * { color: var(--text) !important; }

  /* Typography */
  h1 { font-weight: 600; font-size: 2.4rem; letter-spacing: -0.03em; margin-bottom: 0.2rem; }
  h2 { font-weight: 500; font-size: 1.35rem; letter-spacing: -0.02em;
       color: var(--text); margin-top: 2.2rem; margin-bottom: 0.6rem; }
  h3 { font-weight: 500; font-size: 1rem; color: var(--muted); margin-bottom: 0.5rem; }
  p, label { color: var(--text); }
  .muted { color: var(--muted); font-size: 0.92rem; }

  /* Card */
  .cw-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 1.4rem 1.6rem;
    margin-bottom: 0.6rem;
  }
  .cw-card h3 { margin-top: 0; }

  /* Hero number */
  .cw-hero {
    font-size: 4.2rem;
    font-weight: 300;
    letter-spacing: -0.04em;
    line-height: 1;
    margin: 0.3rem 0 0.4rem 0;
  }
  .cw-hero.high { color: var(--danger); }
  .cw-hero.low  { color: var(--good); }
  .cw-hero.mid  { color: var(--accent); }

  .cw-verdict {
    font-size: 1rem; color: var(--muted); margin-bottom: 0.8rem;
  }

  /* Metrics row */
  div[data-testid="stMetric"] {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 1rem 1.1rem;
  }
  div[data-testid="stMetricLabel"] p { color: var(--muted) !important; font-size: 0.85rem; }
  div[data-testid="stMetricValue"]   { color: var(--text);  font-weight: 500; }

  /* Buttons */
  .stButton>button {
    background: var(--accent);
    color: #0b0d10;
    border: 0;
    border-radius: 10px;
    font-weight: 600;
    padding: 0.55rem 1.4rem;
    transition: transform .06s ease;
  }
  .stButton>button:hover { transform: translateY(-1px); filter: brightness(1.05); }

  /* Dataframes */
  div[data-testid="stDataFrame"] { background: var(--surface); border-radius: 10px; }

  /* Tag pills */
  .cw-tag {
    display: inline-block; padding: 2px 10px; border-radius: 999px;
    font-size: 0.78rem; margin-right: 6px;
    background: var(--surface-2); color: var(--muted);
    border: 1px solid var(--border);
  }
  .cw-tag.good   { color: var(--good);   border-color: #2a4030; }
  .cw-tag.danger { color: var(--danger); border-color: #4a2828; }
  .cw-tag.info   { color: var(--accent); border-color: #204040; }
</style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Artifact loading (cached)
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def load_model() -> xgb.XGBClassifier:
    path = PATHS.artifacts_dir / PATHS.model_file
    if not path.exists():
        st.error(f"Model not found at {path}. Run `python -m src.modeling.train` first.")
        st.stop()
    booster = xgb.Booster()
    booster.load_model(path.as_posix())
    # Wrap as sklearn-style classifier so predict_proba stays one-liner.
    clf = xgb.XGBClassifier()
    clf._Booster = booster
    clf.n_classes_ = 2
    return clf


@st.cache_resource(show_spinner=False)
def load_explainer() -> shap.TreeExplainer:
    path = PATHS.artifacts_dir / PATHS.explainer_file
    with open(path, "rb") as f:
        return pickle.load(f)


@st.cache_resource(show_spinner=False)
def load_neighbors():
    return load_index()


@st.cache_data(show_spinner=False)
def load_reference() -> pd.DataFrame:
    return pd.read_csv(PATHS.artifacts_dir / PATHS.reference_csv)


model = load_model()
explainer = load_explainer()
neighbor_index = load_neighbors()
reference = load_reference()


# ---------------------------------------------------------------------------
# Sidebar — customer profile inputs
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### Customer profile")
    st.caption("All features are editable. Defaults = dataset medians.")

    with st.expander("Tenure & billing", expanded=True):
        tenure = st.slider("Tenure (months)", 0, 72, 12)
        monthly_charges = st.slider("Monthly charges ($)", 0.0, 150.0, 70.0, step=0.5)
        paperless_billing = st.toggle("Paperless billing", value=True)

    with st.expander("Demographics", expanded=False):
        gender = st.radio("Gender", ["Female", "Male"], horizontal=True)
        senior = st.toggle("Senior citizen", value=False)
        partner = st.toggle("Has partner", value=False)
        dependents = st.toggle("Has dependents", value=False)

    with st.expander("Contract & payment", expanded=True):
        contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
        payment = st.selectbox(
            "Payment method",
            ["Electronic check", "Mailed check",
             "Bank transfer (automatic)", "Credit card (automatic)"],
        )

    with st.expander("Services", expanded=False):
        phone_service = st.toggle("Phone service", value=True)
        multiple_lines = st.selectbox("Multiple lines",
                                      ["No", "Yes", "No phone service"])
        internet = st.selectbox("Internet service", ["DSL", "Fiber optic", "No"])
        online_security = st.toggle("Online security", value=False)
        online_backup = st.toggle("Online backup", value=False)
        device_protection = st.toggle("Device protection", value=False)
        tech_support = st.toggle("Tech support", value=False)
        streaming_tv = st.toggle("Streaming TV", value=False)
        streaming_movies = st.toggle("Streaming movies", value=False)


# ---------------------------------------------------------------------------
# Assemble feature row (must exactly match training order)
# ---------------------------------------------------------------------------
def build_row() -> pd.Series:
    # Derived features, mirroring sql/feature_view.sql exactly.
    total_charges = monthly_charges * tenure if tenure > 0 else monthly_charges
    avg_monthly_spend = total_charges / tenure if tenure > 0 else 0.0
    spend_trend = monthly_charges - avg_monthly_spend
    num_addons = sum([
        online_security, online_backup, device_protection,
        tech_support, streaming_tv, streaming_movies,
    ])

    row = {
        "tenure": tenure,
        "monthly_charges": monthly_charges,
        "total_charges": total_charges,
        "avg_monthly_spend": avg_monthly_spend,
        "spend_trend": spend_trend,
        "num_addon_services": num_addons,

        "senior_citizen": int(senior),
        "is_male": int(gender == "Male"),
        "has_partner": int(partner),
        "has_dependents": int(dependents),
        "phone_service": int(phone_service),
        "paperless_billing": int(paperless_billing),
        "is_new_customer": int(tenure <= 6),
        "is_loyal_customer": int(tenure >= 60),

        "multiplelines_yes":     int(multiple_lines == "Yes"),
        "multiplelines_nophone": int(multiple_lines == "No phone service"),

        "internet_fiber": int(internet == "Fiber optic"),
        "internet_none":  int(internet == "No"),

        "online_security_yes":   int(online_security),
        "online_backup_yes":     int(online_backup),
        "device_protection_yes": int(device_protection),
        "tech_support_yes":      int(tech_support),
        "streaming_tv_yes":      int(streaming_tv),
        "streaming_movies_yes":  int(streaming_movies),

        "contract_one_year": int(contract == "One year"),
        "contract_two_year": int(contract == "Two year"),

        "pay_electronic_check": int(payment == "Electronic check"),
        "pay_mailed_check":     int(payment == "Mailed check"),
        "pay_bank_transfer":    int(payment == "Bank transfer (automatic)"),
        "pay_credit_card":      int(payment == "Credit card (automatic)"),
    }
    return pd.Series(row)[FEATURES].astype(float)


row = build_row()
X = row.to_frame().T


# ---------------------------------------------------------------------------
# Predict
# ---------------------------------------------------------------------------
dmat = xgb.DMatrix(X.values, feature_names=FEATURES)
proba = float(model.get_booster().predict(dmat)[0])

verdict_class = "high" if proba >= 0.66 else ("mid" if proba >= 0.33 else "low")
verdict_word = {"high": "High risk", "mid": "Elevated risk", "low": "Low risk"}[verdict_class]


# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.markdown("# Churnwise")
st.markdown(
    '<p class="muted">Customer-level churn intelligence — probability, '
    'explanation, economics, and comparable cases.</p>',
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Panel 1 — headline + ROI metrics
# ---------------------------------------------------------------------------
col_hero, col_metrics = st.columns([1.1, 1.4])

with col_hero:
    st.markdown('<div class="cw-card">', unsafe_allow_html=True)
    st.markdown('<h3>Churn probability</h3>', unsafe_allow_html=True)
    st.markdown(
        f'<div class="cw-hero {verdict_class}">{proba * 100:.1f}%</div>',
        unsafe_allow_html=True,
    )
    st.markdown(f'<div class="cw-verdict">{verdict_word}</div>', unsafe_allow_html=True)
    st.progress(min(max(proba, 0.0), 1.0))
    st.markdown("</div>", unsafe_allow_html=True)

with col_metrics:
    roi = score_single(
        churn_prob=proba,
        avg_monthly_spend=row["avg_monthly_spend"],
        tenure_months=int(row["tenure"]),
    )
    m1, m2, m3 = st.columns(3)
    m1.metric("Projected LTV", f"${roi.projected_ltv:,.0f}",
              help=f"Avg monthly spend × {ECON.ltv_horizon_months}-mo horizon, "
                   "tempered by tenure confidence.")
    m2.metric("Expected loss if no action", f"${roi.expected_loss:,.0f}",
              help="P(churn) × projected LTV.")
    m3.metric("Expected save from outreach", f"${roi.expected_value_save:,.0f}",
              delta=f"ROI {roi.roi:+.1f}×" if not np.isnan(roi.roi) else None,
              help=f"P(churn) × {ECON.acceptance_rate:.0%} acceptance × LTV − "
                   f"${ECON.offer_cost:.0f} offer cost.")

    if roi.recommend_contact:
        st.markdown(
            '<span class="cw-tag good">✓ Recommend outreach</span>'
            '<span class="cw-tag info">expected value positive</span>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            '<span class="cw-tag">Skip outreach</span>'
            '<span class="cw-tag">expected value ≤ 0</span>',
            unsafe_allow_html=True,
        )


# ---------------------------------------------------------------------------
# Panel 2 — SHAP waterfall
# ---------------------------------------------------------------------------
st.markdown("## Why the model said that")
st.markdown('<p class="muted">Each bar is one feature pushing the prediction '
            'up (toward churn) or down (toward retention).</p>',
            unsafe_allow_html=True)

shap_values = explainer.shap_values(X)
if isinstance(shap_values, list):  # older SHAP return shape
    shap_values = shap_values[1] if len(shap_values) == 2 else shap_values[0]

expected_value = explainer.expected_value
if isinstance(expected_value, (list, np.ndarray)):
    expected_value = float(np.ravel(expected_value)[-1])

explanation = shap.Explanation(
    values=shap_values[0],
    base_values=expected_value,
    data=X.values[0],
    feature_names=[pretty(c) for c in FEATURES],
)

plt.style.use("dark_background")
fig = plt.figure(figsize=(9, 5.5))
shap.plots.waterfall(explanation, max_display=10, show=False)
fig = plt.gcf()
fig.patch.set_facecolor("#14171c")
for ax in fig.axes:
    ax.set_facecolor("#14171c")
    for spine in ax.spines.values():
        spine.set_color("#232831")
    ax.tick_params(colors="#ececec")
    for txt in ax.texts:
        txt.set_color("#ececec")
st.pyplot(fig, use_container_width=True)
plt.close(fig)


# ---------------------------------------------------------------------------
# Panel 3 — What-if levers
# ---------------------------------------------------------------------------
st.markdown("## What-if: retention levers")
st.markdown('<p class="muted">Simulate common retention interventions and '
            'see the probability delta. Sorted by most reduction first.</p>',
            unsafe_allow_html=True)

selected_levers = st.multiselect(
    "Levers to test",
    options=list(LEVERS.keys()),
    default=list(LEVERS.keys()),
    label_visibility="collapsed",
)


def _predict(df: pd.DataFrame) -> np.ndarray:
    d = xgb.DMatrix(df[FEATURES].astype(float).values, feature_names=FEATURES)
    return model.get_booster().predict(d)


def _shap(df: pd.DataFrame) -> np.ndarray:
    vals = explainer.shap_values(df[FEATURES].astype(float))
    if isinstance(vals, list):
        vals = vals[1] if len(vals) == 2 else vals[0]
    return np.asarray(vals)


if selected_levers:
    results = simulate(
        baseline_row=row,
        baseline_prob=proba,
        levers=selected_levers,
        predict_fn=_predict,
        shap_fn=_shap,
    )
    whatif_df = pd.DataFrame([
        {
            "Lever": r.lever,
            "New probability": f"{r.new_prob * 100:.1f}%",
            "Δ vs. baseline": f"{r.delta * 100:+.1f} pp",
            "Top driver shifted": pretty(r.top_drivers[0][0]) if r.top_drivers else "—",
        }
        for r in results
    ])
    st.dataframe(whatif_df, use_container_width=True, hide_index=True)


# ---------------------------------------------------------------------------
# Panel 4 — Customers like this one
# ---------------------------------------------------------------------------
st.markdown("## Customers like this one")
st.markdown('<p class="muted">The 10 closest historical customers by '
            'feature profile — and what happened to them.</p>',
            unsafe_allow_html=True)

k = st.slider("Neighbours to show", 5, 15, 10, label_visibility="collapsed")
result = neighbor_index.query(row, k=k)

c1, c2, c3 = st.columns(3)
c1.metric("Historical churn rate", f"{result['churn_rate'] * 100:.0f}%",
          help=f"{result['n_churned']} of {k} similar customers churned.")
c2.metric("Median tenure", f"{result['median_tenure']:.0f} mo")
c3.metric("Retained", f"{result['n_retained']} / {k}")

# Narrative sentence — the thing non-technical stakeholders trust.
st.markdown(
    f"<p style='margin-top:0.6rem;'><strong>{result['n_churned']} of {k}</strong> "
    f"customers with a profile similar to this one eventually churned. Median "
    f"tenure in the cohort was {result['median_tenure']:.0f} months.</p>",
    unsafe_allow_html=True,
)

display_df = result["neighbors"].copy()
display_df["churned"] = display_df["churned"].map({1: "Churned", 0: "Retained"})
display_df.columns = ["Customer", "Outcome", "Tenure (mo)",
                      "Monthly $", "Total $", "Distance"]
st.dataframe(display_df, use_container_width=True, hide_index=True)
