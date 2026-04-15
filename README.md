# Churnwise

**Customer-level churn intelligence — probability, explanation, economics, and comparable cases.**

> Churn prediction stops being useful the moment it becomes just a probability. Churnwise turns a score into a decision: *who* to contact, *why* they're leaving, *what* to offer them, and *who* they look like in the history books.

---

## What this is

A refactor of a single-notebook Random Forest churn model into a modular pipeline with a Snowflake-backed ELT layer, an XGBoost + SHAP modeling layer, and a Streamlit dashboard that goes beyond "here's a probability" — it tells you the business case for acting on it.

The project is built around the Kaggle Telco Customer Churn dataset, but nothing in the architecture is dataset-specific. Swap the feature view SQL and the feature manifest, and the rest follows.

---

## The five pieces

| Piece | Module | What it does |
|---|---|---|
| **Snowflake ELT** | `src/data_pipeline/snowflake_elt.py` | Loads the raw CSV to an internal stage, creates a feature view in native SQL (coalescing, business ratios, one-hot encoding — no pandas leakage) |
| **XGBoost + SHAP training** | `src/modeling/train.py` | Pulls the feature view, trains XGBoost with `scale_pos_weight` (no SMOTE — synthetic samples break calibration and distort SHAP), saves model + TreeExplainer + reference training set |
| **Retention ROI engine** | `src/retention/roi.py` | Converts churn probability into expected save-value: `P(churn) × acceptance_rate × projected_LTV − offer_cost`. Produces a ranked save-list, not a flat score column |
| **What-if simulator** | `src/retention/whatif.py` | Six retention levers (contract extension, auto-pay switch, add-on upsell, discount) with per-customer probability deltas and the SHAP drivers that moved |
| **Customers-like-this-one** | `src/similarity/neighbor_index.py` | Nearest-neighbour index over the training set: "7 of 10 similar customers churned" as a sanity check against the model's probability |

Plus a Streamlit dashboard (`src/app/dashboard.py`) that threads all five together with a dark, minimalist aesthetic.

And one design-stage experiment: [`experiments/agentic_retention_copilot.md`](experiments/agentic_retention_copilot.md) — an agent that reads the save-list, picks the right lever per customer (by math, not by LLM judgment), drafts outreach grounded in SHAP drivers, and logs outcomes back for retraining.

---

## Why the architecture looks like this

A few decisions worth calling out:

**Feature logic lives in SQL.** `sql/feature_view.sql` is the authoritative definition of the training matrix. Python consumes it, never re-derives it. The original notebook computed `total_charges` imputation, one-hot encoding, and scaling in pandas — which meant the app and the training script could silently disagree on what a feature means. Putting the logic in the warehouse kills that class of bug.

**`scale_pos_weight` instead of SMOTE.** SMOTE synthesises minority samples that don't exist. The model learns to predict the synthetic distribution, calibration breaks, and SHAP values reflect the interpolated geometry rather than real customers. `scale_pos_weight` tells the gradient booster to weight positive-class errors higher at the loss function — same imbalance correction, real samples.

**ROI scoring is separate from probability scoring.** A 95% churn probability on a customer with $20/mo spend and 1 month tenure is worth less than a 60% probability on a $120/mo customer with 4 years of history. Ranking by probability alone burns retention budget on wrong customers. The ROI engine gets its own module because it's the actual product output — the probability is an intermediate value.

**Neighbour lookup is not a gimmick.** SHAP charts convince ML engineers. "7 of 10 customers like this one churned" convinces retention VPs. Both audiences matter; the dashboard serves both.

---

## Quick start

```bash
# 1. Install
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 2. Configure Snowflake + economics
cp .env.example .env      # or edit the included .env in place
# fill in SNOWFLAKE_ACCOUNT, USER, PASSWORD, WAREHOUSE ...

# 3. Load data + build the feature view in Snowflake
python -m src.data_pipeline.snowflake_elt

# 4. Train model + build artifacts
python -m src.modeling.train
# produces:
#   artifacts/xgb_churn.json
#   artifacts/shap_explainer.pkl
#   artifacts/reference_training.csv
#   artifacts/neighbor_index.pkl
#   artifacts/metrics.json

# 5. Launch the dashboard
streamlit run src/app/dashboard.py
```

---

## Repository layout

```
churnwise/
├── README.md
├── requirements.txt
├── .env                          # template; populate before use, never commit
├── data/
│   └── WA_Fn-UseC_-Telco-Customer-Churn.csv
├── sql/
│   └── feature_view.sql          # authoritative feature definition
├── src/
│   ├── utils/
│   │   ├── config.py             # env loader, typed config dataclasses
│   │   └── features.py           # single source of truth: feature column names
│   ├── data_pipeline/
│   │   ├── snowflake_elt.py      # CSV → stage → RAW table → feature view
│   │   └── snowflake_reader.py   # reusable read helper
│   ├── modeling/
│   │   └── train.py              # XGBoost + SHAP training
│   ├── retention/
│   │   ├── roi.py                # expected-value save-list scoring
│   │   └── whatif.py             # lever-based counterfactual simulator
│   ├── similarity/
│   │   └── neighbor_index.py     # nearest-neighbour case lookup
│   └── app/
│       └── dashboard.py          # Streamlit UI
├── experiments/
│   └── agentic_retention_copilot.md
└── artifacts/                    # regenerable; gitignored
```

---

## Configuration reference

Every setting is environment-driven, no hardcoded values in code.

| Variable | Purpose |
|---|---|
| `SNOWFLAKE_*` | Connection (account, user, password, role, warehouse, database, schema) |
| `RAW_TABLE` / `FEATURE_VIEW` / `INTERNAL_STAGE` | ELT object names |
| `RETENTION_OFFER_COST` | Fixed cost of a single retention outreach. Default $25 |
| `OFFER_ACCEPTANCE_RATE` | Expected fraction of contacted customers who accept and stay. Default 0.30 — **measure this in a holdout, don't trust the default** |
| `MONTHS_LTV_HORIZON` | How many months of forward spend to count as LTV. Default 24 |
| `ARTIFACTS_DIR` | Where models and indexes live |

---

## What it looks like

The dashboard is built for a single decision loop:

1. **Top:** churn probability as a big number, with verdict colour (green / teal / red).
2. **ROI metrics row:** projected LTV, expected loss if you do nothing, expected value of outreach, with a "recommend contact" pill.
3. **SHAP waterfall:** the top drivers pushing this specific customer toward or away from churn, labelled with human-readable feature names.
4. **What-if levers:** a table showing each intervention's new probability and delta, sorted by most reduction first.
5. **Customers like this one:** the 10 nearest historical customers, their outcomes, and a one-sentence summary ("7 of 10 churned").

Dark mode by default. No gradients, no emoji-heavy headers, no auto-spinning loading animations — a data tool that takes itself seriously.

---

## Not included, by design

- **No retraining scheduler.** Airflow / Dagster / Prefect is a deployment choice. The modules are cron-safe; wiring is the operator's call.
- **No authentication layer on the dashboard.** Streamlit apps for internal use should sit behind whatever SSO the company already runs. Building auth into the app would be wrong.
- **No A/B testing framework.** The agentic copilot doc flags this as the open question that matters; solving it properly means integrating with the company's experimentation platform, which is out of scope for a public repo.
- **No drift monitoring.** The original plan included PSI / feature drift scoring; it was cut because a static Kaggle dataset cannot produce meaningful drift, and shipping code that pretends to monitor drift against itself would be performative.

---

## Credit

Base dataset and problem framing from the original churn prediction notebook by Aarsh Desai. The refactor, Snowflake layer, retention ROI engine, what-if simulator, and similarity lookup are new work on top of that foundation.
