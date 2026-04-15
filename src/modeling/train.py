"""Train the XGBoost churn model.

Pulls the feature view from Snowflake, trains XGBoost using scale_pos_weight
(no SMOTE — synthetic minority samples distort calibration and SHAP values),
evaluates, then saves:

  artifacts/xgb_churn.json         booster in XGBoost's native JSON format
  artifacts/shap_explainer.pkl     TreeExplainer fitted on the booster
  artifacts/reference_training.csv training matrix used by the app for
                                   baselines, neighbor lookup, and what-if
                                   defaults

Neighbor index for case-based reasoning is built by the similarity module
(invoked at the end of training).
"""
from __future__ import annotations

import json
import logging
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import shap
import xgboost as xgb
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

from src.data_pipeline.snowflake_reader import fetch_feature_frame
from src.utils.config import PATHS
from src.utils.features import FEATURES, ID_COL, TARGET

log = logging.getLogger("churnwise.train")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
)

RANDOM_STATE = 42


def _sanity_check(df: pd.DataFrame) -> None:
    missing = [c for c in FEATURES + [TARGET, ID_COL] if c not in df.columns]
    if missing:
        raise RuntimeError(
            f"Feature view is missing expected columns: {missing}. "
            "Re-run the ELT step or update src/utils/features.py."
        )
    if df[TARGET].isna().any():
        raise RuntimeError("Target column contains NaNs — check feature_view.sql")


def _split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    X = df[FEATURES].astype(float)
    y = df[TARGET].astype(int)
    return train_test_split(X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)


def _train_xgb(X_train: pd.DataFrame, y_train: pd.Series) -> xgb.XGBClassifier:
    # scale_pos_weight handles imbalance natively without synthesising rows.
    # Ratio = negatives / positives from the training split.
    n_neg = int((y_train == 0).sum())
    n_pos = int((y_train == 1).sum())
    spw = n_neg / max(n_pos, 1)
    log.info("Class balance: neg=%d pos=%d → scale_pos_weight=%.3f", n_neg, n_pos, spw)

    model = xgb.XGBClassifier(
        n_estimators=400,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.85,
        colsample_bytree=0.85,
        min_child_weight=2,
        reg_lambda=1.0,
        scale_pos_weight=spw,
        objective="binary:logistic",
        eval_metric="aucpr",
        tree_method="hist",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    model.fit(X_train, y_train, verbose=False)
    return model


def _evaluate(model: xgb.XGBClassifier, X_test: pd.DataFrame, y_test: pd.Series) -> dict:
    proba = model.predict_proba(X_test)[:, 1]
    preds = (proba >= 0.5).astype(int)
    metrics = {
        "roc_auc": float(roc_auc_score(y_test, proba)),
        "pr_auc": float(average_precision_score(y_test, proba)),
        "n_test": int(len(y_test)),
        "confusion_matrix": confusion_matrix(y_test, preds).tolist(),
    }
    log.info("Test ROC-AUC=%.4f  PR-AUC=%.4f", metrics["roc_auc"], metrics["pr_auc"])
    log.info("\n%s", classification_report(y_test, preds, digits=3))
    return metrics


def _save(model: xgb.XGBClassifier, X_train: pd.DataFrame, y_train: pd.Series,
          ids_train: pd.Series, metrics: dict) -> None:
    art = PATHS.artifacts_dir

    # Booster — JSON format is forward-compatible across XGBoost versions.
    model_path = art / PATHS.model_file
    model.get_booster().save_model(model_path.as_posix())
    log.info("Saved model → %s", model_path)

    # TreeExplainer is cheap to construct but we cache it so the app boots fast.
    explainer = shap.TreeExplainer(model)
    with open(art / PATHS.explainer_file, "wb") as f:
        pickle.dump(explainer, f)
    log.info("Saved explainer → %s", art / PATHS.explainer_file)

    # Reference training set: features + target + id. Used by the dashboard for
    # baseline distributions, the neighbor index, and what-if defaults. Storing
    # as CSV (not parquet) for maximum portability.
    ref = X_train.copy()
    ref[TARGET] = y_train.values
    ref[ID_COL] = ids_train.values
    ref_path = art / PATHS.reference_csv
    ref.to_csv(ref_path, index=False)
    log.info("Saved reference training CSV → %s (%d rows)", ref_path, len(ref))

    (art / "metrics.json").write_text(json.dumps(metrics, indent=2))


def run() -> None:
    log.info("Pulling feature frame from Snowflake …")
    df = fetch_feature_frame()
    _sanity_check(df)
    log.info("Got %d rows / %d cols", *df.shape)

    # Keep ids aligned to training split for the reference CSV.
    df = df.reset_index(drop=True)
    ids = df[ID_COL]
    X = df[FEATURES].astype(float)
    y = df[TARGET].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )
    ids_train = ids.loc[X_train.index]

    model = _train_xgb(X_train, y_train)
    metrics = _evaluate(model, X_test, y_test)
    _save(model, X_train, y_train, ids_train, metrics)

    # Build the neighbor index for case-based reasoning. Kept out of this file
    # to keep training single-purpose.
    from src.similarity.neighbor_index import build_and_save_index  # lazy import

    build_and_save_index()
    log.info("Training pipeline complete.")


if __name__ == "__main__":
    try:
        run()
    except Exception:
        log.exception("Training failed")
        sys.exit(1)
