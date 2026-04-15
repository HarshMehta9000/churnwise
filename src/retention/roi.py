"""Retention ROI engine.

Turns churn probabilities into ranked business actions. For each customer:

    expected_loss       = P(churn) × projected_ltv
    expected_value_save = P(churn) × acceptance_rate × projected_ltv - offer_cost
    roi                 = expected_value_save / offer_cost

Where projected_ltv is the customer's historical avg monthly spend × the
configured LTV horizon (default 24 months). This avoids the common mistake
of scoring every customer as equal — a high-probability low-value customer
is not worth the same contact effort as a mid-probability high-value one.

The dashboard uses this to produce a "contact these N customers this week"
save-list sorted by expected value, not by raw probability.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.utils.config import ECON


@dataclass(frozen=True)
class ROIResult:
    projected_ltv: float
    expected_loss: float
    expected_value_save: float
    roi: float
    recommend_contact: bool


def score_single(churn_prob: float, avg_monthly_spend: float,
                 tenure_months: int | None = None) -> ROIResult:
    """Score one customer. Used by the dashboard's single-customer view."""
    horizon = ECON.ltv_horizon_months
    # If the customer has very short history, temper LTV by their tenure —
    # we don't know their behaviour well enough to assume full horizon.
    confidence = 1.0 if tenure_months is None else min(1.0, (tenure_months + 1) / 12)
    projected_ltv = float(avg_monthly_spend) * horizon * confidence

    expected_loss = churn_prob * projected_ltv
    expected_save = churn_prob * ECON.acceptance_rate * projected_ltv - ECON.offer_cost
    roi = expected_save / ECON.offer_cost if ECON.offer_cost > 0 else np.nan

    return ROIResult(
        projected_ltv=round(projected_ltv, 2),
        expected_loss=round(expected_loss, 2),
        expected_value_save=round(expected_save, 2),
        roi=round(roi, 3),
        recommend_contact=expected_save > 0,
    )


def score_batch(df: pd.DataFrame, proba: np.ndarray) -> pd.DataFrame:
    """Score a whole frame. `df` must contain avg_monthly_spend and tenure columns.

    Returns the original frame with ROI columns appended, sorted by
    expected_value_save descending — i.e. the save-list.
    """
    horizon = ECON.ltv_horizon_months
    confidence = np.minimum(1.0, (df["tenure"].to_numpy() + 1) / 12)
    projected_ltv = df["avg_monthly_spend"].to_numpy() * horizon * confidence

    expected_loss = proba * projected_ltv
    expected_save = proba * ECON.acceptance_rate * projected_ltv - ECON.offer_cost
    roi = np.where(ECON.offer_cost > 0, expected_save / ECON.offer_cost, np.nan)

    out = df.copy()
    out["churn_prob"] = proba
    out["projected_ltv"] = projected_ltv.round(2)
    out["expected_loss"] = expected_loss.round(2)
    out["expected_value_save"] = expected_save.round(2)
    out["roi"] = roi.round(3)
    out["recommend_contact"] = out["expected_value_save"] > 0
    return out.sort_values("expected_value_save", ascending=False).reset_index(drop=True)
