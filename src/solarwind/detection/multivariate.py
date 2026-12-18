"""Multivariate unsupervised anomaly detection models.

Fits all scalers and models strictly on the training partition to prevent leakage:
1. Isolation Forest (tree-based global isolation).
2. Local Outlier Factor in novelty mode (local density contrast).
3. PCA Reconstruction Error (interpretable linear-subspace residual).
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import RobustScaler

from solarwind.config import load_detectors_config


def fit_and_score_multivariate(
    df: pd.DataFrame,
    feature_cols: list[str],
    train_mask: pd.Series,
    random_seed: int = 42,
    include_lof: bool = True,
) -> tuple[dict[str, pd.Series], dict[str, Any]]:
    """Fit RobustScaler and multivariate unsupervised detectors on train_mask only."""
    det_cfg = load_detectors_config()["ml_detectors"]
    valid_all = df[feature_cols].notna().all(axis=1)
    fit_mask = train_mask & valid_all

    X_train_raw = df.loc[fit_mask, feature_cols].to_numpy(dtype=float)
    X_all_raw = df.loc[valid_all, feature_cols].to_numpy(dtype=float)

    scaler = RobustScaler()
    X_train = scaler.fit_transform(X_train_raw)
    X_all = scaler.transform(X_all_raw)

    # Clip extreme scaled values only for distance/PCA numerical stability? No: keep true extremes,
    # only guard against inf/nan (none expected after valid_all mask).
    scores: dict[str, pd.Series] = {}
    meta: dict[str, Any] = {
        "n_train_rows": int(fit_mask.sum()),
        "n_scored_rows": int(valid_all.sum()),
        "n_features": len(feature_cols),
        "features": feature_cols,
        "runtimes_sec": {},
    }

    # 1. Isolation Forest
    t0 = time.perf_counter()
    if_cfg = det_cfg["isolation_forest"]
    iso = IsolationForest(
        n_estimators=int(if_cfg["n_estimators"]),
        max_samples=int(if_cfg["max_samples"]),
        contamination="auto",
        random_state=random_seed,
        n_jobs=-1,
    )
    iso.fit(X_train)
    iso_raw = -iso.decision_function(X_all)  # Higher = more anomalous
    s_iso = pd.Series(np.nan, index=df.index, dtype=float)
    s_iso.loc[valid_all] = iso_raw
    scores["isolation_forest"] = s_iso
    meta["runtimes_sec"]["isolation_forest"] = round(time.perf_counter() - t0, 2)

    # 2. Local Outlier Factor (novelty=True)
    if include_lof:
        t0 = time.perf_counter()
        lof_cfg = det_cfg["local_outlier_factor"]
        # Deterministic uniform subsample of train (25,000 rows) for reproducible, tractable BallTree queries
        rng = np.random.default_rng(random_seed)
        max_lof_train = min(25000, len(X_train))
        sub_idx = np.sort(rng.choice(len(X_train), size=max_lof_train, replace=False))
        lof = LocalOutlierFactor(
            n_neighbors=int(lof_cfg["n_neighbors"]),
            metric=str(lof_cfg["metric"]),
            novelty=True,
            n_jobs=-1,
        )
        lof.fit(X_train[sub_idx])
        lof_raw = -lof.decision_function(X_all)  # Higher = more anomalous
        s_lof = pd.Series(np.nan, index=df.index, dtype=float)
        s_lof.loc[valid_all] = lof_raw
        scores["local_outlier_factor"] = s_lof
        meta["runtimes_sec"]["local_outlier_factor"] = round(time.perf_counter() - t0, 2)
        meta["lof_train_subsample"] = int(max_lof_train)

    # 3. PCA Reconstruction Error
    t0 = time.perf_counter()
    pca_cfg = det_cfg["pca_reconstruction"]
    n_comp = min(int(pca_cfg["n_components"]), len(feature_cols) - 1)
    pca = PCA(n_components=n_comp, random_state=random_seed)
    pca.fit(X_train)
    X_proj = pca.inverse_transform(pca.transform(X_all))
    recon_err = np.sqrt(np.mean(np.square(X_all - X_proj), axis=1))
    s_pca = pd.Series(np.nan, index=df.index, dtype=float)
    s_pca.loc[valid_all] = recon_err
    scores["pca_reconstruction"] = s_pca
    meta["runtimes_sec"]["pca_reconstruction"] = round(time.perf_counter() - t0, 2)
    meta["pca_explained_variance_ratio_sum"] = round(float(pca.explained_variance_ratio_.sum()), 4)

    return scores, meta
