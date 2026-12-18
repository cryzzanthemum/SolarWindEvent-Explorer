"""Exploratory Data Analysis (EDA) tables and publication-grade figures."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from solarwind.config import get_paths


CORE_META = [
    ("v_sw", "Solar Wind Speed V_sw", "km/s", "#1f77b4", False),
    ("n_p", "Proton Density N_p", "cm⁻³", "#2ca02c", True),
    ("t_p", "Proton Temperature T_p", "K", "#d62728", True),
    ("b_mag", "IMF Magnitude |B|", "nT", "#9467bd", True),
    ("b_z_gsm", "IMF B_z (GSM)", "nT", "#e67e22", False),
    ("dst_nt", "Final Dst Index", "nT", "#34495e", False),
]


def compute_summary_tables(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute robust and classical distributional summaries overall and by year."""
    rows = []
    for col, label, unit, _, _ in CORE_META:
        s = df[col].dropna()
        med = float(s.median())
        mad = float((s - med).abs().median())
        q25, q75 = float(s.quantile(0.25)), float(s.quantile(0.75))
        rows.append(
            {
                "parameter": col,
                "label": label,
                "unit": unit,
                "valid_hours": int(len(s)),
                "missing_pct": round(float(df[col].isna().mean() * 100.0), 3),
                "mean": round(float(s.mean()), 3),
                "std": round(float(s.std()), 3),
                "median": round(med, 3),
                "iqr": round(q75 - q25, 3),
                "mad": round(mad, 3),
                "p01": round(float(s.quantile(0.01)), 3),
                "p05": round(float(s.quantile(0.05)), 3),
                "p95": round(float(s.quantile(0.95)), 3),
                "p99": round(float(s.quantile(0.99)), 3),
                "min": round(float(s.min()), 3),
                "max": round(float(s.max()), 3),
                "skewness": round(float(stats.skew(s)), 3),
                "excess_kurtosis": round(float(stats.kurtosis(s)), 3),
            }
        )
    summary_df = pd.DataFrame(rows)

    yearly_rows = []
    for yr, grp in df.groupby("year"):
        r: dict[str, object] = {"year": int(yr), "sunspot_r_mean": round(float(grp["sunspot_r"].mean()), 1)}
        for col, _, _, _, _ in CORE_META:
            s = grp[col].dropna()
            r[f"{col}_median"] = round(float(s.median()), 2)
            r[f"{col}_iqr"] = round(float(s.quantile(0.75) - s.quantile(0.25)), 2)
            r[f"{col}_p99"] = round(float(s.quantile(0.99)), 2)
            if col in ("b_z_gsm", "dst_nt"):
                r[f"{col}_p01"] = round(float(s.quantile(0.01)), 2)
        yearly_rows.append(r)
    yearly_df = pd.DataFrame(yearly_rows)
    return summary_df, yearly_df


def plot_distributions_and_cycle(df: pd.DataFrame, out_path: Path) -> None:
    """Plot marginal distributions (with robust markers) and Solar Cycle 24 evolution."""
    fig, axes = plt.subplots(3, 2, figsize=(12.0, 9.2), dpi=180)
    fig.patch.set_facecolor("white")

    for ax, (col, label, unit, color, use_log) in zip(axes.flat, CORE_META):
        s = df[col].dropna()
        if use_log:
            vals = np.log10(s[s > 0])
            ax.hist(vals, bins=75, color=color, alpha=0.72, edgecolor="none", density=True)
            med, p99 = float(vals.median()), float(vals.quantile(0.99))
            ax.axvline(med, color="#111111", linestyle="-", linewidth=1.4, label=f"Median ({10**med:.1f})")
            ax.axvline(p99, color="#c0392b", linestyle="--", linewidth=1.2, label=f"P99 ({10**p99:.1f})")
            ax.set_xlabel(f"log₁₀({col})  [{unit}]", fontsize=9)
        else:
            p001, p999 = float(s.quantile(0.001)), float(s.quantile(0.999))
            clipped = s[(s >= p001) & (s <= p999)]
            ax.hist(clipped, bins=75, color=color, alpha=0.72, edgecolor="none", density=True)
            med = float(s.median())
            ax.axvline(med, color="#111111", linestyle="-", linewidth=1.4, label=f"Median ({med:.1f})")
            if col in ("b_z_gsm", "dst_nt"):
                p01 = float(s.quantile(0.01))
                ax.axvline(p01, color="#c0392b", linestyle="--", linewidth=1.2, label=f"P01 ({p01:.1f})")
            else:
                p99 = float(s.quantile(0.99))
                ax.axvline(p99, color="#c0392b", linestyle="--", linewidth=1.2, label=f"P99 ({p99:.1f})")
            ax.set_xlabel(f"{label} [{unit}]", fontsize=9)

        ax.set_title(label, fontsize=10.5, fontweight="bold")
        ax.set_ylabel("Density", fontsize=8.5)
        ax.legend(fontsize=8, frameon=True, facecolor="white", framealpha=0.85)
        ax.grid(alpha=0.25, linestyle="--")

    fig.suptitle(
        "Marginal Distributions of Core Solar-Wind Parameters and Final Dst (2009–2020 UTC, Hourly)",
        fontsize=12,
        fontweight="bold",
        y=0.995,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.975])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_autocorrelation_and_correlations(df: pd.DataFrame, out_path: Path) -> dict[str, float]:
    """Plot 30-day autocorrelation (showing 27-day Bartels recurrence) and Spearman heatmap."""
    lags = np.arange(0, 721, 6)  # 0 to 30 days in 6-hour steps
    acf_params = [
        ("v_sw", "V_sw", "#1f77b4"),
        ("b_mag", "|B|", "#9467bd"),
        ("n_p", "N_p", "#2ca02c"),
        ("b_z_gsm", "B_z (GSM)", "#e67e22"),
        ("dst_nt", "Dst", "#34495e"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8), gridspec_kw={"width_ratios": [1.25, 1.0]}, dpi=180)
    fig.patch.set_facecolor("white")

    lag27_vals: dict[str, float] = {}
    for col, label, color in acf_params:
        s = df[col]
        vals = [float(s.autocorr(lag=int(l))) for l in lags]
        ax1.plot(lags / 24.0, vals, label=label, color=color, linewidth=1.6)
        lag27_vals[col] = round(float(s.autocorr(lag=648)), 4)

    ax1.axvline(27.0, color="#c0392b", linestyle="--", linewidth=1.2, alpha=0.85, label="27-day Bartels rotation")
    ax1.axhline(0.0, color="#555555", linewidth=0.8)
    ax1.set_xlim(0, 30)
    ax1.set_ylim(-0.15, 1.02)
    ax1.set_xlabel("Lag (Days)", fontsize=9.5)
    ax1.set_ylabel("Autocorrelation r(lag)", fontsize=9.5)
    ax1.set_title("Temporal Autocorrelation & 27-Day Solar Rotation Recurrence", fontsize=10.5, fontweight="bold")
    ax1.legend(fontsize=8.2, loc="upper right", frameon=True)
    ax1.grid(alpha=0.3, linestyle="--")

    # Right panel: Spearman rank correlation matrix
    corr_cols = ["v_sw", "n_p", "t_p", "b_mag", "b_z_gsm", "dst_nt", "sunspot_r"]
    corr_labels = ["V_sw", "N_p", "T_p", "|B|", "B_z", "Dst", "SSN (R)"]
    corr = df[corr_cols].corr(method="spearman")

    im = ax2.imshow(corr.values, cmap="RdBu_r", vmin=-1.0, vmax=1.0)
    ax2.set_xticks(range(len(corr_labels)))
    ax2.set_xticklabels(corr_labels, rotation=35, ha="right", fontsize=9)
    ax2.set_yticks(range(len(corr_labels)))
    ax2.set_yticklabels(corr_labels, fontsize=9)
    ax2.set_title("Pairwise Spearman Rank Correlations (Hourly)", fontsize=10.5, fontweight="bold")
    for i in range(len(corr_labels)):
        for j in range(len(corr_labels)):
            val = corr.values[i, j]
            txt_color = "white" if abs(val) > 0.55 else "#111111"
            ax2.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=8, color=txt_color)
    cbar = fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)
    cbar.set_label("Spearman ρ", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return lag27_vals


def run_eda() -> None:
    paths = get_paths()
    df = pd.read_parquet(paths["processed"] / "solar_wind_features.parquet")

    summary_df, yearly_df = compute_summary_tables(df)
    summary_df.to_csv(paths["tables"] / "eda_summary_stats.csv", index=False)
    yearly_df.to_csv(paths["tables"] / "eda_yearly_stats.csv", index=False)

    plot_distributions_and_cycle(df, paths["figures"] / "fig02_eda_distributions_solar_cycle.png")
    lag27_vals = plot_autocorrelation_and_correlations(
        df, paths["figures"] / "fig03_eda_autocorrelation_correlations.png"
    )

    # Cross-check derived P_dyn and E_y against OMNI2 provided columns
    p_corr = float(df["p_dyn_calc_npa"].corr(df["flow_pressure"]))
    ey_corr = float(df["e_y_gsm_calc_mvm"].corr(df["e_field"]))

    eda_meta = {
        "lag_27d_autocorrelation": lag27_vals,
        "p_dyn_vs_omni_corr": round(p_corr, 5),
        "e_y_vs_omni_corr": round(ey_corr, 5),
        "ml_features_complete_pct": round(float(df["ml_features_complete"].mean() * 100.0), 3),
    }
    (paths["outputs"] / "eda_diagnostics.json").write_text(json.dumps(eda_meta, indent=2), encoding="utf-8")
    print("[eda] EDA tables and figures complete:", eda_meta)


if __name__ == "__main__":
    run_eda()
