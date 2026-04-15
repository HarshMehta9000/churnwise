"""Counterfactual what-if simulator.

Given a baseline customer vector and a set of proposed interventions
("switch to 2-year contract", "add tech support", "move off electronic
check"), re-score and report the probability delta plus which SHAP drivers
moved most.

Why this matters: a churn probability by itself doesn't tell the retention
team what to *do*. The simulator exposes the actual levers the model
responds to, per customer, so the team can test plays before making offers.

The levers below cover the interventions a telco retention team realistically
has. Adding more is a one-file change.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Lever definitions
# ---------------------------------------------------------------------------
# Each lever is a small function that mutates a copy of the customer row.
# Using functions (not dicts of column→value) so compound effects like
# "switch contract" can reset other contract flags atomically.

def _switch_contract_one_year(row: dict) -> dict:
    row["contract_one_year"] = 1
    row["contract_two_year"] = 0
    return row


def _switch_contract_two_year(row: dict) -> dict:
    row["contract_one_year"] = 0
    row["contract_two_year"] = 1
    return row


def _add_tech_support(row: dict) -> dict:
    row["tech_support_yes"] = 1
    row["num_addon_services"] = row.get("num_addon_services", 0) + 1
    return row


def _add_online_security(row: dict) -> dict:
    row["online_security_yes"] = 1
    row["num_addon_services"] = row.get("num_addon_services", 0) + 1
    return row


def _move_off_electronic_check(row: dict) -> dict:
    # Customers paying by electronic check churn at ~2x the rate of auto-pay
    # customers in this dataset. Modelling a move to credit-card auto-pay.
    row["pay_electronic_check"] = 0
    row["pay_mailed_check"] = 0
    row["pay_bank_transfer"] = 0
    row["pay_credit_card"] = 1
    return row


def _discount_10_pct(row: dict) -> dict:
    # 10% price cut. Also update avg_monthly_spend to stay consistent.
    row["monthly_charges"] = row["monthly_charges"] * 0.9
    if "avg_monthly_spend" in row:
        row["avg_monthly_spend"] = row["avg_monthly_spend"] * 0.9
    return row


LEVERS: dict[str, Callable[[dict], dict]] = {
    "Move to 1-year contract": _switch_contract_one_year,
    "Move to 2-year contract": _switch_contract_two_year,
    "Add tech support": _add_tech_support,
    "Add online security": _add_online_security,
    "Switch to credit-card auto-pay": _move_off_electronic_check,
    "10% monthly discount": _discount_10_pct,
}


# ---------------------------------------------------------------------------
# Simulator
# ---------------------------------------------------------------------------
@dataclass
class LeverResult:
    lever: str
    new_prob: float
    delta: float  # new_prob - baseline_prob; negative is good
    top_drivers: list[tuple[str, float]]  # (feature, shap_delta) sorted by |delta|


def simulate(
    baseline_row: pd.Series,
    baseline_prob: float,
    levers: list[str],
    predict_fn: Callable[[pd.DataFrame], np.ndarray],
    shap_fn: Callable[[pd.DataFrame], np.ndarray],
    top_k: int = 3,
) -> list[LeverResult]:
    """Apply each lever, re-score, return sorted by most probability reduction.

    predict_fn:  takes a DataFrame, returns 1D churn probabilities
    shap_fn:     takes a DataFrame, returns 2D SHAP values (n_rows × n_features)
    """
    baseline_shap = shap_fn(baseline_row.to_frame().T)[0]
    results: list[LeverResult] = []

    for name in levers:
        if name not in LEVERS:
            continue
        mutated = LEVERS[name](baseline_row.to_dict().copy())
        mutated_df = pd.DataFrame([mutated])[baseline_row.index]

        new_prob = float(predict_fn(mutated_df)[0])
        new_shap = shap_fn(mutated_df)[0]

        shap_delta = new_shap - baseline_shap
        order = np.argsort(-np.abs(shap_delta))[:top_k]
        drivers = [(str(baseline_row.index[i]), float(shap_delta[i])) for i in order]

        results.append(LeverResult(
            lever=name,
            new_prob=new_prob,
            delta=new_prob - baseline_prob,
            top_drivers=drivers,
        ))

    # Best lever first = largest negative delta.
    return sorted(results, key=lambda r: r.delta)
