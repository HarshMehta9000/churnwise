"""Centralised configuration.

Every module imports from here rather than touching os.environ directly. One
place to mock in tests, one place to change defaults.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")


def _req(key: str) -> str:
    v = os.getenv(key)
    if not v:
        raise RuntimeError(f"Missing required env var: {key}")
    return v


@dataclass(frozen=True)
class SnowflakeCfg:
    account: str
    user: str
    password: str
    role: str
    warehouse: str
    database: str
    schema: str

    @classmethod
    def from_env(cls) -> "SnowflakeCfg":
        return cls(
            account=_req("SNOWFLAKE_ACCOUNT"),
            user=_req("SNOWFLAKE_USER"),
            password=_req("SNOWFLAKE_PASSWORD"),
            role=os.getenv("SNOWFLAKE_ROLE", "SYSADMIN"),
            warehouse=_req("SNOWFLAKE_WAREHOUSE"),
            database=_req("SNOWFLAKE_DATABASE"),
            schema=_req("SNOWFLAKE_SCHEMA"),
        )


@dataclass(frozen=True)
class Paths:
    artifacts_dir: Path
    model_file: str
    explainer_file: str
    reference_csv: str
    neighbor_index_file: str
    local_csv: Path


@dataclass(frozen=True)
class ELTCfg:
    raw_table: str
    feature_view: str
    internal_stage: str


@dataclass(frozen=True)
class EconCfg:
    offer_cost: float
    acceptance_rate: float
    ltv_horizon_months: int


def paths() -> Paths:
    art = PROJECT_ROOT / os.getenv("ARTIFACTS_DIR", "artifacts")
    art.mkdir(parents=True, exist_ok=True)
    return Paths(
        artifacts_dir=art,
        model_file=os.getenv("MODEL_FILE", "xgb_churn.json"),
        explainer_file=os.getenv("EXPLAINER_FILE", "shap_explainer.pkl"),
        reference_csv=os.getenv("REFERENCE_CSV", "reference_training.csv"),
        neighbor_index_file=os.getenv("NEIGHBOR_INDEX_FILE", "neighbor_index.pkl"),
        local_csv=PROJECT_ROOT / os.getenv(
            "LOCAL_CSV_PATH", "data/WA_Fn-UseC_-Telco-Customer-Churn.csv"
        ),
    )


def elt() -> ELTCfg:
    return ELTCfg(
        raw_table=os.getenv("RAW_TABLE", "RAW_TELCO_CUSTOMERS"),
        feature_view=os.getenv("FEATURE_VIEW", "VW_CUSTOMER_FEATURES"),
        internal_stage=os.getenv("INTERNAL_STAGE", "CHURNWISE_STAGE"),
    )


def econ() -> EconCfg:
    return EconCfg(
        offer_cost=float(os.getenv("RETENTION_OFFER_COST", "25")),
        acceptance_rate=float(os.getenv("OFFER_ACCEPTANCE_RATE", "0.30")),
        ltv_horizon_months=int(os.getenv("MONTHS_LTV_HORIZON", "24")),
    )


PATHS = paths()
ELT = elt()
ECON = econ()
