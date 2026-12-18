"""Causal physical and temporal feature engineering for hourly solar-wind data.

All rolling windows are strictly trailing (causal) so no future observations
ever leak into earlier timestamps. Missing values are never silently interpolated.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from solarwind.config import get_paths, load_detectors_config, load_study_config


def expected_proton_temp_k(v_sw: pd.Series) -> pd.Series:
    """Empirical expected solar-wind proton temperature T_exp(V_sw) in Kelvin.

    Follows Lopez (1987) / Richardson & Cane (1995):
      V_sw < 500 km/s:  T_exp = (0.031 * V_sw - 5.1)^2 * 1e3 K
      V_sw >= 500 km/s: T_exp = (0.51 * V_sw - 142.0) * 1e3 K
    Values below 5,000 K are floored to avoid non-physical low-speed extrapolation.
    """
    v = v_sw.to_numpy(dtype=float)
    t_exp = np.where(
        v < 500.0,
        np.square(np.maximum(0.031 * v - 5.1, 0.5)) * 1e3,
        np.maximum(0.51 * v - 142.0, 5.0) * 1e3,
    )
    t_exp = np.where(np.isnan(v), np.nan, np.maximum(t_exp, 5000.0))
    return pd.Series(t_exp, index=v_sw.index)


def _rolling_median_mad_z(
    series: pd.Series,
    window: int,
    min_periods: int,
    mad_scale: float = 1.4826,
    train_mask: pd.Series | None = None,
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Strictly causal trailing rolling median, MAD, and robust z-score.

    Uses the fast causal approximation MAD_t = median_k(|x_k - med_k|) with an
    IQR-based numerical floor computed strictly on train_mask when provided.
    """
    roll_med = series.rolling(window=window, min_periods=min_periods).median()
    abs_dev = (series - roll_med).abs()
    roll_mad = abs_dev.rolling(window=window, min_periods=min_periods).median()
    # Guard against locally zero MAD using a tiny floor relative to Train-only IQR
    ref_series = series.loc[train_mask] if train_mask is not None else series
    iqr = float(ref_series.quantile(0.75) - ref_series.quantile(0.25))
    mad_floor = max(1e-6, 0.02 * iqr)
    denom = np.maximum(roll_mad * mad_scale, mad_floor)
    rz = (series - roll_med) / denom
    return roll_med, roll_mad, rz


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute physical diagnostics and causal temporal features."""
    det_cfg = load_detectors_config()
    feat_cfg = det_cfg["features"]
    w_short = int(feat_cfg["rolling_windows_hours"]["short"])      # 24 h
    w_bartels = int(feat_cfg["rolling_windows_hours"]["bartels"])  # 648 h (27 d)
    min_frac = float(feat_cfg["min_periods_fraction"])
    bz_thresh = float(feat_cfg["southward_bz_threshold_nt"])

    out = df.copy()

    # 1. Explicit log10 transforms for right-skewed positive physical variables
    out["log10_n_p"] = np.where(out["n_p"] > 0, np.log10(out["n_p"]), np.nan)
    out["log10_t_p"] = np.where(out["t_p"] > 0, np.log10(out["t_p"]), np.nan)
    out["log10_b_mag"] = np.where(out["b_mag"] > 0, np.log10(out["b_mag"]), np.nan)

    # 2. Heliophysical diagnostics
    # Pure-proton dynamic pressure estimate (nPa)
    out["p_dyn_calc_npa"] = 1.6726e-6 * out["n_p"] * np.square(out["v_sw"])
    # Dawn-dusk motional electric field E_y = -V_sw * B_z(GSM) * 1e-3 (mV/m)
    out["e_y_gsm_calc_mvm"] = -out["v_sw"] * out["b_z_gsm"] * 1e-3
    out["e_y_rect_mvm"] = np.maximum(0.0, out["e_y_gsm_calc_mvm"])

    # Southward IMF magnitude and sustained trailing duration / integral (strictly causal)
    out["bz_south_nt"] = np.where(out["b_z_gsm"].notna(), np.maximum(0.0, -out["b_z_gsm"]), np.nan)
    bz_is_south = (out["b_z_gsm"] <= bz_thresh).astype(float).where(out["b_z_gsm"].notna(), np.nan)
    out["bz_south_dur_6h"] = bz_is_south.rolling(window=6, min_periods=3).sum()
    out["bz_south_dur_12h"] = bz_is_south.rolling(window=12, min_periods=6).sum()
    out["bz_south_int_12h"] = out["bz_south_nt"].rolling(window=12, min_periods=6).sum()

    # Expected proton temperature ratio (low in ICME ejecta, high in sheaths/SIRs)
    out["t_exp_k"] = expected_proton_temp_k(out["v_sw"])
    out["log10_t_ratio"] = np.where(
        (out["t_p"] > 0) & (out["t_exp_k"] > 0),
        np.log10(out["t_p"] / out["t_exp_k"]),
        np.nan,
    )

    # 3. Causal short-scale rates of change (shocks, stream interfaces, compressions)
    out["dv_sw_1h"] = out["v_sw"].diff(1)
    out["dv_sw_3h"] = out["v_sw"].diff(3)
    out["dlog10_n_p_1h"] = out["log10_n_p"].diff(1)
    out["dlog10_b_mag_1h"] = out["log10_b_mag"].diff(1)
    out["db_z_gsm_1h"] = out["b_z_gsm"].diff(1)

    # 4. Causal 24-hour trailing variability (distinguishes turbulent sheaths from smooth clouds)
    for col in ["v_sw", "log10_n_p", "log10_t_p", "log10_b_mag", "b_z_gsm"]:
        out[f"{col}_roll24_mean"] = out[col].rolling(w_short, min_periods=int(w_short * min_frac)).mean()
        out[f"{col}_roll24_std"] = out[col].rolling(w_short, min_periods=int(w_short * min_frac)).std()

    # 5. Causal 27-day (Bartels rotation) rolling robust z-scores for the 5 core parameters
    # Use log10 transforms for heavily skewed positive quantities so upper/lower tails are balanced
    transformed_core = {
        "v_sw": "v_sw",
        "n_p": "log10_n_p",
        "t_p": "log10_t_p",
        "b_mag": "log10_b_mag",
        "b_z_gsm": "b_z_gsm",
    }
    min_p_bartels = int(w_bartels * min_frac)
    train_mask = (out["split"] == "train") if "split" in out.columns else None
    if train_mask is not None and not train_mask.any():
        train_mask = None
    for short_name, col in transformed_core.items():
        med, mad, rz = _rolling_median_mad_z(
            out[col], window=w_bartels, min_periods=min_p_bartels, train_mask=train_mask
        )
        out[f"roll27d_med_{short_name}"] = med
        out[f"roll27d_mad_{short_name}"] = mad
        out[f"rz27d_{short_name}"] = rz

    # Feature completeness flag for multivariate ML feature vector
    ml_feature_cols = get_ml_feature_columns()
    out["ml_features_complete"] = out[ml_feature_cols].notna().all(axis=1)

    return out


def get_ml_feature_columns() -> list[str]:
    """Canonical multivariate feature set (all strictly causal, physically motivated)."""
    return [
        # Core 5 physical state (log-scaled for skewed positive quantities)
        "v_sw",
        "log10_n_p",
        "log10_t_p",
        "log10_b_mag",
        "b_z_gsm",
        # Physical diagnostics
        "log10_t_ratio",
        "bz_south_int_12h",
        "e_y_rect_mvm",
        # Causal short-term transitions & 24h local variability
        "dv_sw_3h",
        "dlog10_n_p_1h",
        "dlog10_b_mag_1h",
        "log10_b_mag_roll24_std",
        "b_z_gsm_roll24_std",
        # Causal 27-day local baseline deviations
        "rz27d_v_sw",
        "rz27d_n_p",
        "rz27d_t_p",
        "rz27d_b_mag",
        "rz27d_b_z_gsm",
    ]


def get_raw_core_feature_columns() -> list[str]:
    """Minimal 5-parameter physical state (used for ablation study vs engineered features)."""
    return ["v_sw", "log10_n_p", "log10_t_p", "log10_b_mag", "b_z_gsm"]


def run_feature_engineering() -> pd.DataFrame:
    paths = get_paths()
    df = pd.read_parquet(paths["processed"] / "solar_wind_hourly.parquet")
    feat_df = build_features(df)
    out_path = paths["processed"] / "solar_wind_features.parquet"
    feat_df.to_parquet(out_path, index=False)
    print(
        f"[features] Engineered features saved to {out_path} "
        f"(rows={len(feat_df):,}, ml_features_complete={feat_df['ml_features_complete'].mean()*100:.2f}%)."
    )
    return feat_df


if __name__ == "__main__":
    run_feature_engineering()
