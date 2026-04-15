"""Feature manifest: the authoritative list of columns the model consumes.

Kept here (not scattered across train/app/similarity) so renaming or adding a
feature is a one-file change. Mirrors the output columns of sql/feature_view.sql.
"""
from __future__ import annotations

ID_COL = "customer_id"
TARGET = "churn"

# Numeric features (standardised at inference for neighbor search only — XGBoost
# doesn't need scaling).
NUMERIC: list[str] = [
    "tenure",
    "monthly_charges",
    "total_charges",
    "avg_monthly_spend",
    "spend_trend",
    "num_addon_services",
]

# Binary / one-hot columns (already 0/1 in the feature view).
BINARY: list[str] = [
    "senior_citizen", "is_male", "has_partner", "has_dependents",
    "phone_service", "paperless_billing", "is_new_customer", "is_loyal_customer",
    "multiplelines_yes", "multiplelines_nophone",
    "internet_fiber", "internet_none",
    "online_security_yes", "online_backup_yes", "device_protection_yes",
    "tech_support_yes", "streaming_tv_yes", "streaming_movies_yes",
    "contract_one_year", "contract_two_year",
    "pay_electronic_check", "pay_mailed_check",
    "pay_bank_transfer", "pay_credit_card",
]

FEATURES: list[str] = NUMERIC + BINARY


# Human-readable labels for the dashboard. Any feature missing from this map
# falls back to its raw column name, so it's safe to add features without
# touching the UI.
PRETTY: dict[str, str] = {
    "tenure": "Tenure (months)",
    "monthly_charges": "Monthly charges",
    "total_charges": "Total charges to date",
    "avg_monthly_spend": "Average monthly spend",
    "spend_trend": "Recent spend vs. historical avg",
    "num_addon_services": "Number of add-on services",
    "senior_citizen": "Senior citizen",
    "is_male": "Gender = Male",
    "has_partner": "Has partner",
    "has_dependents": "Has dependents",
    "phone_service": "Phone service",
    "paperless_billing": "Paperless billing",
    "is_new_customer": "New customer (≤6 mo)",
    "is_loyal_customer": "Loyal customer (≥60 mo)",
    "multiplelines_yes": "Multiple lines",
    "multiplelines_nophone": "No phone service",
    "internet_fiber": "Internet: Fiber optic",
    "internet_none": "Internet: None",
    "online_security_yes": "Online security",
    "online_backup_yes": "Online backup",
    "device_protection_yes": "Device protection",
    "tech_support_yes": "Tech support",
    "streaming_tv_yes": "Streaming TV",
    "streaming_movies_yes": "Streaming movies",
    "contract_one_year": "Contract: 1-year",
    "contract_two_year": "Contract: 2-year",
    "pay_electronic_check": "Pays by electronic check",
    "pay_mailed_check": "Pays by mailed check",
    "pay_bank_transfer": "Pays by bank transfer",
    "pay_credit_card": "Pays by credit card",
}


def pretty(col: str) -> str:
    return PRETTY.get(col, col)
