"""Neighbor index: "customers like this one."

Builds a NearestNeighbors index over the training set in a standardised
feature space, pickled alongside the scaler and the reference labels/ids.
At inference the dashboard asks: given this customer, find the K most
similar past customers, and report their churn rate, median tenure, and a
few representative cases.

Why it beats a SHAP chart for some stakeholders: "7 of 10 customers like
this one churned within a year" is a story a non-technical retention lead
trusts on sight.

Distance is Euclidean in a space where numeric features are standardised
and binaries are kept as 0/1 (they're already on the same scale). Cosine
was tried but gave worse recall on the sanity checks — the magnitude of
tenure / spend matters here, not just the direction.
"""
from __future__ import annotations

import logging
import pickle
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from src.utils.config import PATHS
from src.utils.features import BINARY, FEATURES, ID_COL, NUMERIC, TARGET

log = logging.getLogger("churnwise.similarity")


@dataclass
class NeighborIndex:
    """Serializable bundle: scaler + index + row-aligned metadata."""
    scaler: StandardScaler
    nn: NearestNeighbors
    ids: np.ndarray          # shape (n,)
    labels: np.ndarray       # shape (n,), 0/1
    tenure: np.ndarray       # shape (n,)
    monthly_charges: np.ndarray
    total_charges: np.ndarray

    def transform(self, row: pd.Series | pd.DataFrame) -> np.ndarray:
        X = row.to_frame().T if isinstance(row, pd.Series) else row
        X = X[FEATURES].astype(float).to_numpy()
        # Scale numerics only; binaries are already 0/1.
        X_scaled = X.copy()
        num_idx = [FEATURES.index(c) for c in NUMERIC]
        X_scaled[:, num_idx] = self.scaler.transform(X[:, num_idx])
        return X_scaled

    def query(self, row: pd.Series, k: int = 10) -> dict:
        vec = self.transform(row)
        dist, idx = self.nn.kneighbors(vec, n_neighbors=k)
        idx = idx[0]
        dist = dist[0]
        neighbors = pd.DataFrame({
            "customer_id": self.ids[idx],
            "churned": self.labels[idx].astype(int),
            "tenure": self.tenure[idx],
            "monthly_charges": self.monthly_charges[idx],
            "total_charges": self.total_charges[idx],
            "distance": dist.round(3),
        })
        churn_rate = float(neighbors["churned"].mean())
        # Summary statistics stakeholders actually want to hear.
        return {
            "neighbors": neighbors,
            "churn_rate": churn_rate,
            "median_tenure": float(neighbors["tenure"].median()),
            "n_churned": int(neighbors["churned"].sum()),
            "n_retained": int((neighbors["churned"] == 0).sum()),
        }


def build_and_save_index() -> Path:
    """Build the neighbor index from the reference training CSV and save."""
    ref_path = PATHS.artifacts_dir / PATHS.reference_csv
    if not ref_path.exists():
        raise FileNotFoundError(
            f"Reference training CSV not found at {ref_path}. "
            "Run src.modeling.train first."
        )
    log.info("Building neighbor index from %s", ref_path)
    df = pd.read_csv(ref_path)

    X = df[FEATURES].astype(float).to_numpy()
    scaler = StandardScaler().fit(X[:, [FEATURES.index(c) for c in NUMERIC]])

    X_scaled = X.copy()
    num_idx = [FEATURES.index(c) for c in NUMERIC]
    X_scaled[:, num_idx] = scaler.transform(X[:, num_idx])

    # ball_tree handles our dim (~30) and sample size (~5k) efficiently and is
    # deterministic. +1 on k because the first neighbor of a training row
    # is itself — the dashboard always calls with fresh inputs so this doesn't
    # matter at inference, but matters for internal sanity checks.
    nn = NearestNeighbors(n_neighbors=15, algorithm="ball_tree", metric="euclidean")
    nn.fit(X_scaled)

    index = NeighborIndex(
        scaler=scaler,
        nn=nn,
        ids=df[ID_COL].to_numpy(),
        labels=df[TARGET].to_numpy(),
        tenure=df["tenure"].to_numpy(),
        monthly_charges=df["monthly_charges"].to_numpy(),
        total_charges=df["total_charges"].to_numpy(),
    )
    out_path = PATHS.artifacts_dir / PATHS.neighbor_index_file
    with open(out_path, "wb") as f:
        pickle.dump(index, f)
    log.info("Saved neighbor index → %s (%d customers)", out_path, len(df))
    return out_path


def load_index() -> NeighborIndex:
    p = PATHS.artifacts_dir / PATHS.neighbor_index_file
    with open(p, "rb") as f:
        return pickle.load(f)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s")
    build_and_save_index()
