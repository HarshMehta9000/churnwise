"""Snowflake read helper used by training and any batch scoring job.

One function: pull the feature view as a pandas DataFrame. Isolated so tests
can monkeypatch it without booting a warehouse.
"""
from __future__ import annotations

import pandas as pd
import snowflake.connector

from src.utils.config import ELT, SnowflakeCfg


def fetch_feature_frame() -> pd.DataFrame:
    cfg = SnowflakeCfg.from_env()
    conn = snowflake.connector.connect(
        account=cfg.account,
        user=cfg.user,
        password=cfg.password,
        role=cfg.role,
        warehouse=cfg.warehouse,
        database=cfg.database,
        schema=cfg.schema,
    )
    try:
        with conn.cursor() as cur:
            cur.execute(f"SELECT * FROM {ELT.feature_view}")
            df = cur.fetch_pandas_all()
    finally:
        conn.close()

    # Snowflake returns columns upper-cased; normalise to lower for python.
    df.columns = [c.lower() for c in df.columns]
    return df
