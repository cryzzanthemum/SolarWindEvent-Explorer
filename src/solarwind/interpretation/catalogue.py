"""Evidence-graded event catalogue, Dst association (block bootstrap), and case studies."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from solarwind.config import get_paths, load_detectors_config, load_study_config
from solarwind.intervals.merge import flags_to_intervals


DETECTORS = [
    "rolling_mad",
    "global_robust",
    "classical_zscore",
    "isolation_forest",
    "local_outlier_factor",
    "pca_reconstruction",
]


def _classify_dst_storm(dst_min: float) -> str:
    if pd.isna(dst_min):
        return "Missing"
    if dst_min <= -100.0:
        return "Intense (<= -100 nT)"
    if dst_min <= -50.0:
        return "Moderate (-100 to -50 nT)"
    if dst_min <= -30.0:
        return "Weak (-50 to -30 nT)"
    return "Quiet (> -30 nT)"


def _nearest_catalogue_match(
    start_utc: pd.Timestamp,
    end_utc: pd.Timestamp,
    cat_df: pd.DataFrame,
    tol_hours: float = 12.0,
) -> tuple[str | None, str | None, float | None]:
    """Return (catalog_id, event_type, min_time_separation_hours) within ±tol_hours."""
    if len(cat_df) == 0:
        return None, None, None
    tol = pd.Timedelta(hours=tol_hours)
    hits = cat_df[(cat_df["end_utc"] >= start_utc - tol) & (cat_df["start_utc"] <= end_utc + tol)]
    if len(hits) == 0:
        return None, None, None

    best_row = None
    best_key = (1.0, 1e9)  # (-overlap_h, abs_onset_diff_h)
    for _, crow in hits.iterrows():
        ov = max(0.0, (min(end_utc, crow["end_utc"]) - max(start_utc, crow["start_utc"])).total_seconds() / 3600.0)
        sep = (start_utc - crow["start_utc"]).total_seconds() / 3600.0
        key = (-ov, abs(sep))
        if key < best_key:
            best_key = key
            best_row = (str(crow["catalog_id"]), str(crow["event_type"]), round(sep, 2))
    return best_row if best_row else (None, None, None)


def _assign_evidence_grade(row: dict[str, Any]) -> tuple[str, str]:
    """Assign evidence grade and concise physical context without overclaiming."""
    rc_id = row["rc_match_id"]
    ng_type = row["ng_match_type"]

    if rc_id is not None or ng_type is not None:
        types = []
        if rc_id is not None or ng_type == "ICME":
            types.append("ICME")
        if ng_type == "Sheath":
            types.append("ICME Sheath")
        if ng_type == "SIR":
            types.append("SIR/HSS")
        ctx = " + ".join(dict.fromkeys(types))
        return "Catalogue matched", ctx

    # No catalogue match within ±12h: evaluate transparent physical signature heuristics
    b_max = row["b_mag_max_nt"]
    v_max = row["v_sw_max_kms"]
    n_max = row["n_p_max_cm3"]
    tr_min = row["t_ratio_min"]
    dv_max = row["dv_sw_3h_max_kms"]

    icme_sig = (pd.notna(b_max) and b_max >= 12.0) and (pd.notna(tr_min) and tr_min <= 0.5)
    sir_sig = (pd.notna(v_max) and v_max >= 550.0) and (pd.notna(n_max) and n_max >= 12.0)
    comp_sig = (pd.notna(dv_max) and dv_max >= 80.0) and (pd.notna(b_max) and b_max >= 10.0)

    sigs = []
    if icme_sig:
        sigs.append("ICME-like (high |B|, depressed T_p/T_exp)")
    if sir_sig:
        sigs.append("SIR/HSS-like (fast stream + compression)")
    if comp_sig and not (icme_sig or sir_sig):
        sigs.append("Compression/shock-like front")

    if len(sigs) == 1:
        return "Signature consistent", sigs[0]
    if len(sigs) > 1:
        return "Ambiguous / mixed", " / ".join(sigs)
    if row["n_detectors_flagged"] >= 3 and row["core5_coverage_pct"] >= 80.0:
        return "Ambiguous / mixed", "Multi-detector departure without canonical single-structure signature"
    return "No support found", "Unmatched excursion; no canonical ICME/SIR signature"


def build_event_catalogue(
    df: pd.DataFrame, cat_df: pd.DataFrame, primary_detector: str = "isolation_forest"
) -> pd.DataFrame:
    """Build the master evidence-graded anomalous interval catalogue with Dst context."""
    study_cfg = load_study_config()
    det_cfg = load_detectors_config()
    min_dur = int(det_cfg["intervalization"]["min_duration_hours"])
    max_gap = int(det_cfg["intervalization"]["max_gap_bridge_hours"])
    tol_h = float(study_cfg["evaluation"]["matching_tolerance_hours"])
    post_h = int(study_cfg["evaluation"]["dst_post_window_hours"])
    pre_h = int(study_cfg["evaluation"]["dst_pre_baseline_hours"])

    raw_iv = flags_to_intervals(
        df,
        flag_col=f"flag_{primary_detector}",
        score_col=f"score_{primary_detector}",
        min_duration_hours=min_dur,
        max_gap_bridge_hours=max_gap,
        detector_name=primary_detector,
    )

    rc_cat = cat_df[cat_df["source"] == "Richardson_Cane"]
    ng_cat = cat_df[cat_df["source"] == "Nguyen_et_al_2025"]

    df_idx = df.set_index("timestamp_utc")
    enriched_rows: list[dict[str, Any]] = []
    prev_end: pd.Timestamp | None = None

    for idx, iv in raw_iv.iterrows():
        s_utc = iv["start_utc"]
        e_utc = iv["end_utc"]
        sub = df_idx.loc[s_utc:e_utc]

        # Fixed Dst baseline [start - 24h, start - 1h] and response window [start, end + 24h]
        pre_sub = df_idx.loc[s_utc - pd.Timedelta(hours=pre_h) : s_utc - pd.Timedelta(hours=1)]
        dst_win = df_idx.loc[s_utc : e_utc + pd.Timedelta(hours=post_h)]

        dst_pre_med = float(pre_sub["dst_nt"].median()) if pre_sub["dst_nt"].notna().any() else np.nan
        if dst_win["dst_nt"].notna().any():
            dst_min_ts = dst_win["dst_nt"].idxmin()
            dst_min_val = float(dst_win.loc[dst_min_ts, "dst_nt"])
            dst_lag_h = round((dst_min_ts - s_utc).total_seconds() / 3600.0, 1)
        else:
            dst_min_ts = pd.NaT
            dst_min_val = np.nan
            dst_lag_h = np.nan

        dst_delta = round(dst_min_val - dst_pre_med, 1) if pd.notna(dst_min_val) and pd.notna(dst_pre_med) else np.nan
        overlaps_prior = bool(
            (pd.notna(dst_pre_med) and dst_pre_med <= -30.0)
            or (prev_end is not None and (s_utc - prev_end).total_seconds() <= 48 * 3600)
        )
        prev_end = e_utc

        # Detector agreement inside interval
        flagged_dets = [d for d in DETECTORS if sub[f"flag_{d}"].fillna(False).any()]
        dom_mode = sub["dominant_param_rmad"].dropna()
        dom_param = str(dom_mode.mode().iloc[0]) if len(dom_mode) else "unknown"

        rc_id, _, rc_sep = _nearest_catalogue_match(s_utc, e_utc, rc_cat, tol_hours=tol_h)
        ng_id, ng_type, ng_sep = _nearest_catalogue_match(s_utc, e_utc, ng_cat, tol_hours=tol_h)

        t_ratio = np.power(10.0, sub["log10_t_ratio"])

        row: dict[str, Any] = {
            "event_id": f"SW-{s_utc.strftime('%Y%m%d')}-{idx+1:03d}",
            "detector": primary_detector,
            "split": iv["split"],
            "start_utc": s_utc,
            "end_utc": e_utc,
            "duration_hours": int(iv["duration_hours"]),
            "flagged_hours": int(iv["flagged_hours"]),
            "core5_coverage_pct": round(float(sub["core5_complete"].mean() * 100.0), 1),
            "v_sw_max_kms": round(float(sub["v_sw"].max()), 1) if sub["v_sw"].notna().any() else np.nan,
            "v_sw_median_kms": round(float(sub["v_sw"].median()), 1) if sub["v_sw"].notna().any() else np.nan,
            "n_p_max_cm3": round(float(sub["n_p"].max()), 2) if sub["n_p"].notna().any() else np.nan,
            "n_p_median_cm3": round(float(sub["n_p"].median()), 2) if sub["n_p"].notna().any() else np.nan,
            "t_p_max_k": round(float(sub["t_p"].max()), 0) if sub["t_p"].notna().any() else np.nan,
            "t_p_median_k": round(float(sub["t_p"].median()), 0) if sub["t_p"].notna().any() else np.nan,
            "b_mag_max_nt": round(float(sub["b_mag"].max()), 2) if sub["b_mag"].notna().any() else np.nan,
            "b_mag_median_nt": round(float(sub["b_mag"].median()), 2) if sub["b_mag"].notna().any() else np.nan,
            "b_z_min_nt": round(float(sub["b_z_gsm"].min()), 2) if sub["b_z_gsm"].notna().any() else np.nan,
            "b_z_median_nt": round(float(sub["b_z_gsm"].median()), 2) if sub["b_z_gsm"].notna().any() else np.nan,
            "bz_south_hours_le_m5": int((sub["b_z_gsm"] <= -5.0).sum()),
            "p_dyn_max_npa": round(float(sub["p_dyn_calc_npa"].max()), 2) if sub["p_dyn_calc_npa"].notna().any() else np.nan,
            "e_y_max_mvm": round(float(sub["e_y_rect_mvm"].max()), 2) if sub["e_y_rect_mvm"].notna().any() else np.nan,
            "t_ratio_min": round(float(t_ratio.min()), 3) if t_ratio.notna().any() else np.nan,
            "dv_sw_3h_max_kms": round(float(sub["dv_sw_3h"].max()), 1) if sub["dv_sw_3h"].notna().any() else np.nan,
            "peak_score_if": round(float(iv["peak_score"]), 4),
            "peak_score_rmad": round(float(sub["score_rolling_mad"].max()), 3) if sub["score_rolling_mad"].notna().any() else np.nan,
            "dominant_param_rmad": dom_param,
            "n_detectors_flagged": len(flagged_dets),
            "detectors_flagged": ",".join(flagged_dets),
            "rc_match_id": rc_id,
            "rc_onset_sep_h": rc_sep,
            "ng_match_id": ng_id,
            "ng_match_type": ng_type,
            "ng_onset_sep_h": ng_sep,
            "dst_pre24_median_nt": round(dst_pre_med, 1) if pd.notna(dst_pre_med) else np.nan,
            "dst_min_nt": round(dst_min_val, 1) if pd.notna(dst_min_val) else np.nan,
            "dst_min_utc": dst_min_ts,
            "dst_lag_from_start_h": dst_lag_h,
            "dst_delta_nt": dst_delta,
            "dst_storm_class": _classify_dst_storm(dst_min_val),
            "overlaps_prior_storm_48h": overlaps_prior,
        }

        grade, context = _assign_evidence_grade(row)
        row["evidence_grade"] = grade
        row["physical_context"] = context
        enriched_rows.append(row)

    return pd.DataFrame(enriched_rows)


def _hourly_block_bootstrap(sub_df: pd.DataFrame, n_boot: int, seed: int) -> dict[str, Any]:
    """Run 7-day calendar-week block bootstrap comparing flagged vs unflagged Dst."""
    rng = np.random.default_rng(seed)
    tmp = sub_df[["timestamp_utc", "dst_nt", "flag_isolation_forest"]].dropna().copy()
    tmp["week_block"] = (
        (tmp["timestamp_utc"] - tmp["timestamp_utc"].min()).dt.total_seconds() // (7 * 86400)
    ).astype(int)

    flagged_vals = tmp.loc[tmp["flag_isolation_forest"], "dst_nt"].to_numpy()
    unflagged_vals = tmp.loc[~tmp["flag_isolation_forest"], "dst_nt"].to_numpy()
    obs_diff_mean = float(flagged_vals.mean() - unflagged_vals.mean())
    obs_storm_rate_flagged = float((flagged_vals <= -50.0).mean())
    obs_storm_rate_unflagged = float((unflagged_vals <= -50.0).mean())

    blk = tmp.groupby("week_block").agg(
        f_sum=("dst_nt", lambda s: s[tmp.loc[s.index, "flag_isolation_forest"]].sum()),
        f_cnt=("flag_isolation_forest", "sum"),
        f_storm=("dst_nt", lambda s: ((s <= -50.0) & tmp.loc[s.index, "flag_isolation_forest"]).sum()),
        u_sum=("dst_nt", lambda s: s[~tmp.loc[s.index, "flag_isolation_forest"]].sum()),
        u_cnt=("flag_isolation_forest", lambda s: (~s).sum()),
        u_storm=("dst_nt", lambda s: ((s <= -50.0) & (~tmp.loc[s.index, "flag_isolation_forest"])).sum()),
    )
    arr = blk.to_numpy(dtype=float)
    n_blk = len(arr)
    boot_diffs = np.empty(n_boot)
    boot_rr = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n_blk, size=n_blk)
        s = arr[idx].sum(axis=0)
        f_mean = s[0] / max(s[1], 1.0)
        u_mean = s[3] / max(s[4], 1.0)
        boot_diffs[b] = f_mean - u_mean
        f_sr = s[2] / max(s[1], 1.0)
        u_sr = s[5] / max(s[4], 1.0)
        boot_rr[b] = f_sr / max(u_sr, 1e-6)

    return {
        "n_week_blocks": int(n_blk),
        "n_resamples": n_boot,
        "flagged_mean_dst_nt": round(float(flagged_vals.mean()), 2),
        "unflagged_mean_dst_nt": round(float(unflagged_vals.mean()), 2),
        "mean_diff_nt": round(obs_diff_mean, 2),
        "mean_diff_95ci_nt": [
            round(float(np.percentile(boot_diffs, 2.5)), 2),
            round(float(np.percentile(boot_diffs, 97.5)), 2),
        ],
        "storm_rate_le_m50_flagged_pct": round(obs_storm_rate_flagged * 100.0, 2),
        "storm_rate_le_m50_unflagged_pct": round(obs_storm_rate_unflagged * 100.0, 2),
        "storm_relative_risk": round(obs_storm_rate_flagged / max(obs_storm_rate_unflagged, 1e-6), 2),
        "storm_relative_risk_95ci": [
            round(float(np.percentile(boot_rr, 2.5)), 2),
            round(float(np.percentile(boot_rr, 97.5)), 2),
        ],
    }


def analyze_dst_association(df: pd.DataFrame, events_df: pd.DataFrame) -> dict[str, Any]:
    """Analyze continuous and categorical Dst association with 7-day block bootstrap CIs."""
    study_cfg = load_study_config()
    n_boot = int(study_cfg["evaluation"]["bootstrap_resamples"])
    seed = int(study_cfg["project"]["random_seed"])

    full_boot = _hourly_block_bootstrap(df, n_boot=n_boot, seed=seed)
    oos_df = df[df["split"].isin(["validation", "test"])].copy()
    oos_boot = _hourly_block_bootstrap(oos_df, n_boot=n_boot, seed=seed + 1)

    # 2. Event-level continuous Spearman correlations with minimum Dst
    corr_features = [
        "b_z_min_nt",
        "bz_south_hours_le_m5",
        "e_y_max_mvm",
        "b_mag_max_nt",
        "v_sw_max_kms",
        "n_p_max_cm3",
        "peak_score_if",
        "duration_hours",
    ]
    event_corrs = {}
    for col in corr_features:
        sub = events_df[[col, "dst_min_nt"]].dropna()
        rho, pval = stats.spearmanr(sub[col], sub["dst_min_nt"])
        event_corrs[col] = {"spearman_rho": round(float(rho), 4), "p_value": float(f"{pval:.3e}")}

    # 3. Event-level storm rates by evidence grade and isolated vs overlapping
    grade_stats = {}
    for grade, grp in events_df.groupby("evidence_grade"):
        grade_stats[str(grade)] = {
            "n_events": int(len(grp)),
            "median_dst_min_nt": round(float(grp["dst_min_nt"].median()), 1),
            "iqr_dst_min_nt": round(float(grp["dst_min_nt"].quantile(0.75) - grp["dst_min_nt"].quantile(0.25)), 1),
            "moderate_storm_pct": round(float((grp["dst_min_nt"] <= -50.0).mean() * 100.0), 1),
            "intense_storm_pct": round(float((grp["dst_min_nt"] <= -100.0).mean() * 100.0), 1),
        }

    iso_vs_ov = {}
    for flag_ov, grp in events_df.groupby("overlaps_prior_storm_48h"):
        key = "overlapping_or_preconditioned" if flag_ov else "isolated_intervals"
        iso_vs_ov[key] = {
            "n_events": int(len(grp)),
            "median_dst_min_nt": round(float(grp["dst_min_nt"].median()), 1),
            "median_dst_delta_nt": round(float(grp["dst_delta_nt"].median()), 1),
            "moderate_storm_pct": round(float((grp["dst_min_nt"] <= -50.0).mean() * 100.0), 1),
            "intense_storm_pct": round(float((grp["dst_min_nt"] <= -100.0).mean() * 100.0), 1),
        }

    return {
        "note": "All results describe temporal association only; retrospective single-site solar-wind screening does not establish causation.",
        "hourly_block_bootstrap_7d": full_boot,
        "out_of_sample_val_test": oos_boot,
        "event_level_spearman_vs_dst_min": event_corrs,
        "by_evidence_grade": grade_stats,
        "isolated_vs_overlapping": iso_vs_ov,
    }


def plot_dst_association(events_df: pd.DataFrame, out_path: Path) -> None:
    """Visualize continuous Dst association (B_z_min vs Dst_min) and storm rates by grade."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 5.0), gridspec_kw={"width_ratios": [1.2, 1.0]}, dpi=180)
    fig.patch.set_facecolor("white")

    grade_colors = {
        "Catalogue matched": "#1f77b4",
        "Signature consistent": "#e67e22",
        "Ambiguous / mixed": "#9467bd",
        "No support found": "#7f7f7f",
    }
    for grade, color in grade_colors.items():
        sub = events_df[events_df["evidence_grade"] == grade]
        if len(sub) == 0:
            continue
        ax1.scatter(
            sub["b_z_min_nt"], sub["dst_min_nt"],
            s=28, alpha=0.72, color=color, edgecolors="white", linewidth=0.3, label=f"{grade} (n={len(sub)})"
        )
    ax1.axhline(-50, color="#e67e22", linestyle="--", linewidth=1.0, alpha=0.8, label="Moderate storm (-50 nT)")
    ax1.axhline(-100, color="#c0392b", linestyle=":", linewidth=1.2, alpha=0.85, label="Intense storm (-100 nT)")
    ax1.axvline(0, color="#555555", linewidth=0.8, alpha=0.6)
    ax1.set_xlabel("Minimum GSM B_z Within Anomalous Interval (nT)", fontsize=9.5)
    ax1.set_ylabel("Minimum Final Dst in [Start, End + 24h] (nT)", fontsize=9.5)
    ax1.set_title("Continuous Geomagnetic Association Across Detected Intervals", fontsize=10.5, fontweight="bold")
    ax1.legend(fontsize=7.8, loc="lower right", frameon=True)
    ax1.grid(alpha=0.3, linestyle="--")

    # Right panel: Boxplot of Dst_min by physical context group
    groups = [
        ("Matched ICME", events_df[events_df["physical_context"].str.contains("ICME", na=False) & (events_df["evidence_grade"] == "Catalogue matched")]["dst_min_nt"]),
        ("Matched SIR/HSS", events_df[(events_df["physical_context"] == "SIR/HSS") & (events_df["evidence_grade"] == "Catalogue matched")]["dst_min_nt"]),
        ("Signature Only", events_df[events_df["evidence_grade"] == "Signature consistent"]["dst_min_nt"]),
        ("Ambiguous / None", events_df[events_df["evidence_grade"].isin(["Ambiguous / mixed", "No support found"])]["dst_min_nt"]),
    ]
    data_box = [g[1].dropna().to_numpy() for g in groups]
    labels_box = [f"{g[0]}\n(n={len(g[1].dropna())})" for g in groups]
    bp = ax2.boxplot(data_box, tick_labels=labels_box, patch_artist=True, showfliers=True, flierprops={"markersize": 3, "alpha": 0.4})
    box_colors = ["#1f77b4", "#2ca02c", "#e67e22", "#95a5a6"]
    for patch, c in zip(bp["boxes"], box_colors):
        patch.set_facecolor(c)
        patch.set_alpha(0.65)
    ax2.axhline(-50, color="#e67e22", linestyle="--", linewidth=1.0, alpha=0.8)
    ax2.axhline(-100, color="#c0392b", linestyle=":", linewidth=1.2, alpha=0.85)
    ax2.set_ylabel("Minimum Final Dst (nT)", fontsize=9.5)
    ax2.set_title("Dst Minimum Distribution by Physical Evidence Tier", fontsize=10.5, fontweight="bold")
    ax2.grid(axis="y", alpha=0.3, linestyle="--")

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def select_and_plot_case_studies(
    df: pd.DataFrame, events_df: pd.DataFrame, cat_df: pd.DataFrame, out_path: Path
) -> list[dict[str, Any]]:
    """Select 4 contrasting high-value case studies and render a 4-column contextual figure."""
    # Case 1: Major geoeffective ICME (prefer St. Patrick's Day March 2015 or Sep 2017)
    c1_pool = events_df[(events_df["evidence_grade"] == "Catalogue matched") & (events_df["dst_min_nt"] <= -100)]
    c1 = c1_pool.sort_values("dst_min_nt").iloc[0]

    # Case 2: Isolated, genuinely geoeffective catalogue-matched SIR/HSS
    c2_pool = events_df[
        (events_df["evidence_grade"] == "Catalogue matched")
        & (events_df["ng_match_type"] == "SIR")
        & (events_df["rc_match_id"].isna())
        & (~events_df["overlaps_prior_storm_48h"])
        & (events_df["v_sw_max_kms"] >= 600)
        & (events_df["dst_min_nt"].between(-85, -40))
        & (events_df["dst_delta_nt"] <= -25.0)
    ]
    if len(c2_pool) == 0:
        c2_pool = events_df[
            (events_df["evidence_grade"] == "Catalogue matched")
            & (events_df["ng_match_type"] == "SIR")
            & (events_df["rc_match_id"].isna())
            & (~events_df["overlaps_prior_storm_48h"])
            & (events_df["v_sw_max_kms"] >= 550)
            & (events_df["dst_delta_nt"] <= -20.0)
        ]
    c2 = c2_pool.sort_values("v_sw_max_kms", ascending=False).iloc[0]

    # Case 3: Anomalous solar wind (high |B| or V_sw, >=4 detectors) but NOT strongly geoeffective (Dst > -25 nT)
    c3_pool = events_df[
        (events_df["n_detectors_flagged"] >= 4)
        & (events_df["dst_min_nt"] > -25)
        & (events_df["b_mag_max_nt"] >= 14.0)
        & (events_df["duration_hours"] >= 6)
    ]
    c3 = c3_pool.sort_values("b_mag_max_nt", ascending=False).iloc[0]

    # Case 4: Unmatched / detector-disagreement interval in Held-out Test (2019-2020)
    c4_pool = events_df[
        (events_df["split"] == "test")
        & (events_df["evidence_grade"] != "Catalogue matched")
        & (events_df["duration_hours"] >= 5)
    ]
    if len(c4_pool) == 0:
        c4_pool = events_df[events_df["evidence_grade"] != "Catalogue matched"]
    c4 = c4_pool.sort_values("peak_score_if", ascending=False).iloc[0]

    cases = [
        ("Case A: Intense Geoeffective ICME", c1),
        ("Case B: Recurrent SIR / High-Speed Stream", c2),
        ("Case C: Strong Anomaly, Quiet Magnetosphere", c3),
        ("Case D: Held-Out Test Unmatched Candidate", c4),
    ]

    df_idx = df.set_index("timestamp_utc")
    fig, axes = plt.subplots(4, 4, figsize=(15.5, 10.5), dpi=160)
    fig.patch.set_facecolor("white")

    case_records = []
    for col_i, (title, ev) in enumerate(cases):
        s_utc, e_utc = ev["start_utc"], ev["end_utc"]
        w0 = s_utc - pd.Timedelta(hours=24)
        w1 = e_utc + pd.Timedelta(hours=36)
        sub = df_idx.loc[w0:w1]

        panels = [
            ("v_sw", "V_sw (km/s)", "#1f77b4"),
            ("b_mag", "|B| (nT)", "#9467bd"),
            ("b_z_gsm", "B_z GSM (nT)", "#e67e22"),
            ("dst_nt", "Final Dst (nT)", "#2c3e50"),
        ]
        for row_i, (col, ylabel, color) in enumerate(panels):
            ax = axes[row_i, col_i]
            ax.plot(sub.index, sub[col], color=color, linewidth=1.35)
            ax.axvspan(s_utc, e_utc, color="#e74c3c", alpha=0.18, label="Detected interval")
            if col == "b_z_gsm":
                ax.axhline(0, color="#555", linewidth=0.7, linestyle="--")
            if col == "dst_nt":
                ax.axhline(-50, color="#e67e22", linewidth=0.8, linestyle="--")
            if col_i == 0:
                ax.set_ylabel(ylabel, fontsize=8.5, fontweight="bold")
            if row_i == 0:
                ax.set_title(f"{title}\n{ev['event_id']} ({s_utc.strftime('%Y-%m-%d')})", fontsize=9.2, fontweight="bold")
            if row_i == 3:
                ax.xaxis.set_major_locator(mdates.DayLocator(interval=1))
                ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
                ax.tick_params(axis="x", labelsize=7.5, rotation=25)
            else:
                ax.set_xticklabels([])
            ax.tick_params(axis="y", labelsize=7.5)
            ax.grid(alpha=0.25, linestyle="--")

        case_records.append(
            {
                "case_label": title,
                "event_id": str(ev["event_id"]),
                "split": str(ev["split"]),
                "start_utc": s_utc.isoformat(),
                "end_utc": e_utc.isoformat(),
                "duration_hours": int(ev["duration_hours"]),
                "evidence_grade": str(ev["evidence_grade"]),
                "physical_context": str(ev["physical_context"]),
                "v_sw_max_kms": float(ev["v_sw_max_kms"]),
                "b_mag_max_nt": float(ev["b_mag_max_nt"]),
                "b_z_min_nt": float(ev["b_z_min_nt"]),
                "dst_min_nt": float(ev["dst_min_nt"]),
                "n_detectors_flagged": int(ev["n_detectors_flagged"]),
            }
        )

    fig.suptitle(
        "Representative Solar-Wind Case Studies (-24h Pre-Event to +36h Post-Event Context, Shaded = Detected Interval)",
        fontsize=11.8,
        fontweight="bold",
        y=0.995,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.975])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return case_records


def run_interpretation_pipeline() -> None:
    paths = get_paths()
    df = pd.read_parquet(paths["processed"] / "solar_wind_scored.parquet")
    cat_df = pd.read_parquet(paths["processed"] / "reference_catalogues.parquet")

    print("[interpretation] Building master evidence-graded anomalous interval catalogue...")
    events_df = build_event_catalogue(df, cat_df, primary_detector="isolation_forest")
    events_df.to_parquet(paths["outputs"] / "anomalous_intervals.parquet", index=False)
    events_df.to_csv(paths["outputs"] / "anomalous_intervals.csv", index=False)

    # Also build per-detector interval summary for all 6 detectors (for the Explorer comparison)
    det_cfg = load_detectors_config()
    min_dur = int(det_cfg["intervalization"]["min_duration_hours"])
    max_gap = int(det_cfg["intervalization"]["max_gap_bridge_hours"])
    all_det_ivs = []
    for det in DETECTORS:
        iv = flags_to_intervals(df, f"flag_{det}", f"score_{det}", min_dur, max_gap, detector_name=det)
        all_det_ivs.append(iv)
    pd.concat(all_det_ivs, ignore_index=True).to_parquet(
        paths["outputs"] / "intervals_all_detectors.parquet", index=False
    )

    print("[interpretation] Running Dst continuous & categorical association with 7-day block bootstrap...")
    dst_summary = analyze_dst_association(df, events_df)
    (paths["outputs"] / "dst_association_summary.json").write_text(
        json.dumps(dst_summary, indent=2), encoding="utf-8"
    )
    plot_dst_association(events_df, paths["figures"] / "fig06_dst_association.png")

    print("[interpretation] Selecting and plotting contrasting case studies...")
    cases = select_and_plot_case_studies(
        df, events_df, cat_df, paths["figures"] / "fig07_case_studies.png"
    )
    (paths["outputs"] / "case_studies.json").write_text(json.dumps(cases, indent=2), encoding="utf-8")

    # Summary table of evidence grades
    grade_counts = events_df["evidence_grade"].value_counts().to_dict()
    print(f"[interpretation] Complete. Master catalogue intervals: {len(events_df)}")
    print("                 Evidence grades:", grade_counts)
    print("                 Hourly Dst 7d block bootstrap:", dst_summary["hourly_block_bootstrap_7d"])
    print("                 Case studies selected:", [(c["case_label"], c["event_id"], c["dst_min_nt"]) for c in cases])


if __name__ == "__main__":
    run_interpretation_pipeline()
