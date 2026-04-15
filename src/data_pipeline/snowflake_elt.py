"""Snowflake ELT: load the raw telco CSV and materialise a feature view.

Flow
----
1. Connect using credentials from .env
2. Ensure database / schema / internal stage exist
3. Create the RAW table matching the Kaggle CSV schema
4. PUT the local CSV onto the internal stage (gzip)
5. COPY INTO the RAW table
6. Execute sql/feature_view.sql with placeholders substituted

Idempotent: reruns truncate the stage and RAW table and rebuild cleanly, so
feature logic changes ship safely.
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Iterable

import snowflake.connector
from snowflake.connector import SnowflakeConnection

from src.utils.config import ELT, PATHS, SnowflakeCfg

log = logging.getLogger("churnwise.elt")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
)

SQL_DIR = Path(__file__).resolve().parents[2] / "sql"

# Schema mirrors WA_Fn-UseC_-Telco-Customer-Churn.csv exactly. Kept in Python
# (not SQL) so adding a column is a one-file change.
RAW_DDL_COLS: list[tuple[str, str]] = [
    ("customerID", "VARCHAR"),
    ("gender", "VARCHAR"),
    ("SeniorCitizen", "VARCHAR"),
    ("Partner", "VARCHAR"),
    ("Dependents", "VARCHAR"),
    ("tenure", "VARCHAR"),
    ("PhoneService", "VARCHAR"),
    ("MultipleLines", "VARCHAR"),
    ("InternetService", "VARCHAR"),
    ("OnlineSecurity", "VARCHAR"),
    ("OnlineBackup", "VARCHAR"),
    ("DeviceProtection", "VARCHAR"),
    ("TechSupport", "VARCHAR"),
    ("StreamingTV", "VARCHAR"),
    ("StreamingMovies", "VARCHAR"),
    ("Contract", "VARCHAR"),
    ("PaperlessBilling", "VARCHAR"),
    ("PaymentMethod", "VARCHAR"),
    ("MonthlyCharges", "VARCHAR"),
    ("TotalCharges", "VARCHAR"),
    ("Churn", "VARCHAR"),
]


def _exec(conn: SnowflakeConnection, sql: str, params: Iterable | None = None) -> list:
    """Uniform logging wrapper around cursor.execute."""
    first_line = sql.strip().splitlines()[0][:120]
    log.info("SQL » %s", first_line)
    with conn.cursor() as cur:
        cur.execute(sql, params) if params else cur.execute(sql)
        try:
            return cur.fetchall()
        except snowflake.connector.errors.NotSupportedError:
            return []


def connect(cfg: SnowflakeCfg) -> SnowflakeConnection:
    log.info("Connecting: account=%s warehouse=%s", cfg.account, cfg.warehouse)
    return snowflake.connector.connect(
        account=cfg.account,
        user=cfg.user,
        password=cfg.password,
        role=cfg.role,
        warehouse=cfg.warehouse,
        database=cfg.database,
        schema=cfg.schema,
        client_session_keep_alive=True,
    )


def ensure_context(conn: SnowflakeConnection, cfg: SnowflakeCfg) -> None:
    _exec(conn, f"CREATE DATABASE IF NOT EXISTS {cfg.database}")
    _exec(conn, f"CREATE SCHEMA   IF NOT EXISTS {cfg.database}.{cfg.schema}")
    _exec(conn, f"USE DATABASE {cfg.database}")
    _exec(conn, f"USE SCHEMA   {cfg.schema}")
    _exec(
        conn,
        f"CREATE STAGE IF NOT EXISTS {ELT.internal_stage} "
        "FILE_FORMAT = (TYPE = CSV FIELD_OPTIONALLY_ENCLOSED_BY='\"' SKIP_HEADER=1)",
    )


def create_raw_table(conn: SnowflakeConnection) -> None:
    cols = ",\n    ".join(f'"{name}" {typ}' for name, typ in RAW_DDL_COLS)
    _exec(conn, f"CREATE OR REPLACE TABLE {ELT.raw_table} (\n    {cols}\n)")


def stage_and_copy(conn: SnowflakeConnection, csv_path: Path) -> None:
    if not csv_path.exists():
        raise FileNotFoundError(f"Local CSV not found: {csv_path}")

    _exec(conn, f"REMOVE @{ELT.internal_stage}")
    # PUT uploads + gzips the file. AUTO_COMPRESS is default; spelt out for clarity.
    _exec(
        conn,
        f"PUT file://{csv_path.as_posix()} @{ELT.internal_stage} "
        "AUTO_COMPRESS=TRUE OVERWRITE=TRUE",
    )
    _exec(
        conn,
        f"""COPY INTO {ELT.raw_table}
FROM @{ELT.internal_stage}
FILE_FORMAT = (TYPE = CSV FIELD_OPTIONALLY_ENCLOSED_BY='"' SKIP_HEADER=1 NULL_IF=('', 'NA'))
ON_ERROR = 'ABORT_STATEMENT'""",
    )
    [(n,)] = _exec(conn, f"SELECT COUNT(*) FROM {ELT.raw_table}")
    log.info("Loaded %s rows into %s", f"{n:,}", ELT.raw_table)


def materialise_feature_view(conn: SnowflakeConnection) -> None:
    template = (SQL_DIR / "feature_view.sql").read_text()
    rendered = (
        template
        .replace("{{RAW_TABLE}}", ELT.raw_table)
        .replace("{{FEATURE_VIEW}}", ELT.feature_view)
    )
    _exec(conn, rendered)
    [(n,)] = _exec(conn, f"SELECT COUNT(*) FROM {ELT.feature_view}")
    log.info("Feature view %s ready — %s rows", ELT.feature_view, f"{n:,}")


def run() -> None:
    cfg = SnowflakeCfg.from_env()
    with connect(cfg) as conn:
        ensure_context(conn, cfg)
        create_raw_table(conn)
        stage_and_copy(conn, PATHS.local_csv)
        materialise_feature_view(conn)
    log.info("ELT complete.")


if __name__ == "__main__":
    try:
        run()
    except Exception:
        log.exception("ELT failed")
        sys.exit(1)
