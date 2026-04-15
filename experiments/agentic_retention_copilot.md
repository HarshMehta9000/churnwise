# Experiment: Agentic retention copilot

**Status:** design sketch, not yet implemented
**Owner:** TBD
**Related modules:** `src/retention/roi.py`, `src/retention/whatif.py`, `src/similarity/neighbor_index.py`

---

## The problem this would solve

The dashboard is excellent for one customer at a time. A retention team running a weekly outreach cycle does not work one customer at a time — they work a *list*. Today that list is a CSV with churn probabilities and maybe a human skimming SHAP charts. Two failure modes show up in practice:

1. **Uniform outreach.** Everyone on the save-list gets the same generic "we value you" email. The what-if simulator already shows that the right intervention differs per customer — a month-to-month fiber customer needs a contract offer, a tech-support-less senior citizen needs a service add-on. That signal is never operationalised.
2. **No learning loop.** Nothing feeds outreach outcomes back into the model. Whether a customer accepted an offer, ignored it, or still churned is lost.

An agent sitting between the model and the retention CRM can close both gaps.

## Proposed shape

A single agent with four tools. Not a multi-agent system — this problem does not need one, and coordination overhead would be pure cost.

### Tools the agent calls

| Tool | Wraps | Purpose |
|---|---|---|
| `score_save_list(segment_filter)` | `retention.roi.score_batch` | Pull the current ranked save-list from the scored batch table |
| `explain_customer(customer_id)` | `shap.TreeExplainer` | Get top-5 SHAP drivers for a specific customer |
| `recommend_lever(customer_id)` | `retention.whatif.simulate` | Run all levers, return the one with the largest negative probability delta plus its driver rationale |
| `find_comparables(customer_id)` | `similarity.neighbor_index.query` | Return 5 similar past customers, split by churned vs retained, so outreach copy can ground in real outcomes |

### Output per customer

The agent produces a structured record, not free-form prose:

```json
{
  "customer_id": "7590-VHVEG",
  "churn_prob": 0.78,
  "expected_value_save": 142.50,
  "recommended_lever": "Move to 2-year contract",
  "rationale_drivers": ["contract_month_to_month", "internet_fiber", "pay_electronic_check"],
  "comparable_outcome": "7 of 10 similar customers churned; 3 retained after contract extension",
  "draft_outreach": "..."
}
```

The `draft_outreach` field is the only LLM-generated text. Everything else is a direct pull from a deterministic tool. This matters: it makes the record auditable and rollback-able if the outreach language itself is poor.

### Outcome logging

An `outreach_log` table in Snowflake with columns: `customer_id, scored_at, recommended_lever, offer_sent_at, accepted, churned_within_90d`. The model retrains quarterly using this as a calibration check — did high-probability customers who accepted offers actually retain at the predicted rate? If not, the calibration drifted or the acceptance rate assumption in `ECON` is wrong.

## What makes this honest vs. slop

Three tests the implementation should pass before shipping:

1. **No tool, no claim.** The agent cannot assert a customer's churn probability, driver, or comparable cohort without a tool call backing it. Hallucinated reasoning on a retention email that reaches a real customer is a brand-damage event, not a bug.
2. **The LLM never picks the lever.** Lever selection is a scored function of probability delta. The LLM's job is translating the chosen lever into outreach copy, not deciding strategy. Agents that pick strategy without math usually pick plausible strategy, not good strategy.
3. **The loop closes.** If outcome logging is not wired up, this is just a mail merge with extra steps. Retention cost tracking is the whole point — without it the model's ROI estimates stay hypothetical forever.

## Open questions

- **Channel.** Email? SMS? In-app? Each has different cost per message, which changes the expected-value threshold for outreach. The ROI module assumes a single offer cost; real deployments need a per-channel offer cost.
- **Frequency capping.** A customer should not receive three retention offers in a month because their probability stayed high across three scoring runs.
- **Holdout.** A fraction of the save-list must get *no* outreach, as a control, so the acceptance rate assumption (currently hardcoded at 0.30 in `.env`) can be measured rather than guessed.

## Why this is an experiment doc and not a module

Every piece above requires judgment calls — channel, frequency caps, holdout size, retraining cadence, what counts as "accepted" — that depend on the company deploying it. Shipping an implementation without those decisions would be shipping a toy. Shipping the design, with the tool surface already built and tested in the other modules, is the honest move.
