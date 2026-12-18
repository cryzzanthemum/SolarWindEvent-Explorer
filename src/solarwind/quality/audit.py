"""Schema validation, physical-bound auditing, cross-checks, and coverage plots."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from solarwind.config import get_paths, load_study_config


def _longest_nan_run(mask: np.ndarray) -> int:
    """Return the longest contiguous True run in a 1D boolean array."""
    if not mask.any():
        return 0
    padded = np.concatenate(([False], mask, [False]))
    diffs = np.diff(padded.astype(int))
    starts = np.where(diffs == 1)[0]
    ends = np.where(diffs == -1)[0]
    return int((ends - starts).max())


def _assign_split(ts: pd.Series, splits_cfg: dict[str, dict[str, str]]) -> pd.Series:
    split = pd.Series("unassigned", index=ts.index, dtype="object")
    for name, bounds in splits_cfg.items():
        s = pd.Timestamp(bounds["start_utc"])
        e = pd.Timestamp(bounds["end_utc"])
        split.loc[(ts >= s) & (ts <= e)] = name
    return split


def audit_and_merge(
    omni_df: pd.DataFrame,
    dst_df: pd.DataFrame,
    omni_sentinels: dict[str, int],
    dst_sentinels: dict[str, int],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Validate OMNI2 and WDC Kyoto Final Dst, merge on UTC hour, and produce audit report."""
    cfg = load_study_config()
    start_utc = pd.Timestamp(cfg["study_window"]["start_utc"])
    end_utc = pd.Timestamp(cfg["study_window"]["end_utc"])

    # Filter to exact study window
    omni = omni_df[(omni_df["timestamp_utc"] >= start_utc) & (omni_df["timestamp_utc"] <= end_utc)].copy()
    dst = dst_df[(dst_df["timestamp_utc"] >= start_utc) & (dst_df["timestamp_utc"] <= end_utc)].copy()

    # Check uniqueness & cadence before merging
    expected_index = pd.date_range(start_utc, end_utc, freq="1h", tz="UTC")
    omni_dups = int(omni["timestamp_utc"].duplicated().sum())
    dst_dups = int(dst["timestamp_utc"].duplicated().sum())

    if omni_dups > 0:
        omni = omni.drop_duplicates(subset=["timestamp_utc"], keep="first")
    if dst_dups > 0:
        dst = dst.drop_duplicates(subset=["timestamp_utc"], keep="first")

    # Reindex onto the complete expected hourly UTC grid so missing hours are explicit NaNs
    base = pd.DataFrame({"timestamp_utc": expected_index})
    merged = base.merge(omni, on="timestamp_utc", how="left").merge(dst, on="timestamp_utc", how="left")

    # Physical sanity bounds (wide, documented in configs/study.yaml) — never drop real extremes
    bounds_masked: dict[str, int] = {}
    for p in cfg["core_parameters"]:
        col = p["name"]
        vmin, vmax = float(p["valid_min"]), float(p["valid_max"])
        raw_col = merged[col]
        oob = raw_col.notna() & ((raw_col < vmin) | (raw_col > vmax))
        bounds_masked[col] = int(oob.sum())
        if bounds_masked[col] > 0:
            merged.loc[oob, col] = np.nan

    # Cross-check 1: OMNI2 |B| (Word 9) vs vector magnitude sqrt(Bx^2 + By_GSM^2 + Bz_GSM^2)
    b_vec_calc = np.sqrt(
        merged["b_x_gse_gsm"] ** 2 + merged["b_y_gsm"] ** 2 + merged["b_z_gsm"] ** 2
    )
    both_b = merged["b_mag"].notna() & b_vec_calc.notna()
    b_diff = merged.loc[both_b, "b_mag"] - b_vec_calc.loc[both_b]
    b_vec_check = {
        "n_compared": int(both_b.sum()),
        "median_diff_nt": float(b_diff.median()),
        "p95_diff_nt": float(b_diff.quantile(0.95)),
        "fraction_b_mag_ge_vec": float((b_diff >= -0.15).mean()),
        "correlation_b_mag_vs_vec": float(merged.loc[both_b, "b_mag"].corr(b_vec_calc.loc[both_b])),
    }

    # Cross-check 2: WDC Kyoto Final Dst vs OMNI2 embedded Dst (Word 41)
    both_dst = merged["dst_nt"].notna() & merged["dst_omni"].notna()
    dst_diff = (merged.loc[both_dst, "dst_nt"] - merged.loc[both_dst, "dst_omni"]).abs()
    dst_cross_check = {
        "n_compared": int(both_dst.sum()),
        "exact_match_fraction": float((dst_diff == 0).mean()),
        "max_abs_diff_nt": float(dst_diff.max()) if len(dst_diff) else None,
        "mean_abs_diff_nt": float(dst_diff.mean()) if len(dst_diff) else None,
        "wdc_version_codes": {
            str(int(k)): int(v)
            for k, v in merged["dst_version_code"].value_counts(dropna=True).items()
        },
    }

    # Assign blocked chronological split label
    merged["split"] = _assign_split(merged["timestamp_utc"], cfg["splits"])

    # Core 5 completeness flag
    core_cols = [p["name"] for p in cfg["core_parameters"]]
    merged["core5_complete"] = merged[core_cols].notna().all(axis=1)
    merged["year"] = merged["timestamp_utc"].dt.year

    # Missingness statistics overall & by year
    tracked_cols = core_cols + ["dst_nt", "flow_pressure", "e_field", "plasma_beta", "sunspot_r"]
    missing_summary: dict[str, Any] = {}
    for col in tracked_cols:
        is_na = merged[col].isna().to_numpy()
        missing_summary[col] = {
            "valid_hours": int((~is_na).sum()),
            "missing_hours": int(is_na.sum()),
            "completeness_pct": round(float((~is_na).mean() * 100.0), 3),
            "longest_gap_hours": _longest_nan_run(is_na),
        }

    yearly_completeness: dict[str, dict[str, float]] = {}
    for yr, grp in merged.groupby("year"):
        yearly_completeness[str(int(yr))] = {
            col: round(float(grp[col].notna().mean() * 100.0), 2)
            for col in core_cols + ["dst_nt", "core5_complete"]
        }
        yearly_completeness[str(int(yr))]["core5_complete"] = round(
            float(grp["core5_complete"].mean() * 100.0), 2
        )

    report = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "study_window": {
            "start_utc": start_utc.isoformat(),
            "end_utc": end_utc.isoformat(),
            "expected_hours": int(len(expected_index)),
            "actual_rows": int(len(merged)),
            "monotonic_increasing": bool(merged["timestamp_utc"].is_monotonic_increasing),
            "omni_duplicate_timestamps_dropped": omni_dups,
            "dst_duplicate_timestamps_dropped": dst_dups,
        },
        "split_counts": {k: int(v) for k, v in merged["split"].value_counts().items()},
        "core5_complete_hours": int(merged["core5_complete"].sum()),
        "core5_complete_pct": round(float(merged["core5_complete"].mean() * 100.0), 3),
        "sentinel_counts_omni": omni_sentinels,
        "sentinel_counts_dst": dst_sentinels,
        "physical_bounds_masked": bounds_masked,
        "b_magnitude_vector_crosscheck": b_vec_check,
        "dst_wdc_vs_omni_crosscheck": dst_cross_check,
        "parameter_missingness": missing_summary,
        "yearly_completeness_pct": yearly_completeness,
    }
    return merged, report


def plot_coverage_missingness(df: pd.DataFrame, out_path: Path) -> None:
    """Create a publication-grade data coverage & completeness figure (2009-2020)."""
    core_labels = {
        "v_sw": "V_sw (km/s)",
        "n_p": "N_p (cm⁻³)",
        "t_p": "T_p (K)",
        "b_mag": "|B| (nT)",
        "b_z_gsm": "B_z GSM (nT)",
        "dst_nt": "Final Dst (nT)",
    }
    cols = list(core_labels.keys())

    # Monthly completeness matrix
    monthly = (
        df.set_index("timestamp_utc")[cols]
        .notna()
        .resample("ME")
        .mean()
        * 100.0
    )

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(11.5, 6.2), gridspec_kw={"height_ratios": [1.3, 1.0]}, dpi=180
    )
    fig.patch.set_facecolor("white")

    # Top panel: Heatmap of monthly completeness
    im = ax1.imshow(
        monthly.T.values,
        aspect="auto",
        cmap="viridis",
        vmin=70.0,
        vmax=100.0,
        interpolation="nearest",
    )
    ax1.set_yticks(range(len(cols)))
    ax1.set_yticklabels([core_labels[c] for c in cols], fontsize=9.5)
    year_ticks = [i for i, d in enumerate(monthly.index) if d.month == 1]
    year_labels = [str(monthly.index[i].year) for i in year_ticks]
    ax1.set_xticks(year_ticks)
    ax1.set_xticklabels(year_labels, fontsize=9)
    ax1.set_title(
        "Monthly Data Completeness Across Solar Cycle 24 (OMNI2 Hourly & WDC Kyoto Final Dst, 2009–2020 UTC)",
        fontsize=11.5,
        fontweight="bold",
        pad=10,
    )
    cbar = fig.colorbar(im, ax=ax1, pad=0.015, fraction=0.025)
    cbar.set_label("Valid Hours (%)", fontsize=9)

    # Bottom panel: Yearly completeness for all 5 core parameters simultaneously + split shading
    yearly_c5 = df.groupby("year")["core5_complete"].mean() * 100.0
    years = yearly_c5.index.to_numpy()
    colors = [
        "#1f77b4" if y <= 2016 else ("#e67e22" if y <= 2018 else "#2ca02c")
        for y in years
    ]
    bars = ax2.bar(years, yearly_c5.values, color=colors, edgecolor="#333333", linewidth=0.6, width=0.72)
    ax2.set_ylim(75, 102)
    ax2.set_ylabel("All 5 Core Params Valid (%)", fontsize=9.5)
    ax2.set_xlabel("Calendar Year (UTC)  —  Blue: Train (2009–2016) | Orange: Validation (2017–2018) | Green: Held-out Test (2019–2020)", fontsize=9)
    ax2.set_xticks(years)
    ax2.grid(axis="y", linestyle="--", alpha=0.4)
    for bar, val in zip(bars, yearly_c5.values):
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + 0.5,
            f"{val:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8,
            color="#222222",
        )

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
