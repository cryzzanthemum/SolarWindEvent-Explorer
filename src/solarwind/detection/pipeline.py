"""End-to-end statistical baselines, multivariate detection, and blocked validation runner."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from solarwind.config import get_paths, load_detectors_config, load_study_config
from solarwind.detection.multivariate import fit_and_score_multivariate
from solarwind.detection.statistical import (
    compute_rolling_mad_score,
    fit_and_score_classical_zscore,
    fit_and_score_global_robust,
)
from solarwind.evaluation.metrics import compute_point_agreement_matrix, match_intervals_to_catalogue
from solarwind.features.engineer import get_ml_feature_columns, get_raw_core_feature_columns
from solarwind.intervals.merge import flags_to_intervals


DETECTOR_LABELS = {
    "rolling_mad": "Rolling MAD (27d)",
    "global_robust": "Global Robust Z",
    "classical_zscore": "Classical Z-Score",
    "isolation_forest": "Isolation Forest",
    "local_outlier_factor": "Local Outlier Factor",
    "pca_reconstruction": "PCA Recon. Error",
}


def _filter_catalogues_to_split(cat_df: pd.DataFrame, df_split: pd.DataFrame) -> pd.DataFrame:
    t0 = df_split["timestamp_utc"].min()
    t1 = df_split["timestamp_utc"].max()
    return cat_df[(cat_df["end_utc"] >= t0) & (cat_df["start_utc"] <= t1)].copy()


def _evaluate_detector_on_split(
    df_split: pd.DataFrame,
    cat_split: pd.DataFrame,
    score_col: str,
    threshold: float,
    detector_name: str,
    min_dur: int,
    max_gap: int,
    tol_h: float,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Apply fixed threshold to a split, merge intervals, and evaluate against catalogues."""
    sub = df_split.copy()
    flag_col = f"_tmp_flag_{detector_name}"
    sub[flag_col] = sub[score_col] >= threshold
    valid_h = int(sub[score_col].notna().sum())
    flagged_h = int(sub[flag_col].fillna(False).sum())
    period_years = len(sub) / 8766.0

    intervals = flags_to_intervals(
        sub, flag_col=flag_col, score_col=score_col,
        min_duration_hours=min_dur, max_gap_bridge_hours=max_gap,
        detector_name=detector_name,
    )

    # Evaluate against (a) Richardson & Cane ICMEs, (b) Nguyen SIRs, (c) Combined Nguyen ICME+SIR+Sheath
    rc_cat = cat_split[cat_split["source"] == "Richardson_Cane"]
    sir_cat = cat_split[(cat_split["source"] == "Nguyen_et_al_2025") & (cat_split["event_type"] == "SIR")]
    all_ng_cat = cat_split[cat_split["source"] == "Nguyen_et_al_2025"]

    res_all, _ = match_intervals_to_catalogue(
        intervals, all_ng_cat, tolerance_hours=tol_h,
        period_years=period_years, flagged_hours=flagged_h, valid_hours=valid_h,
    )
    res_rc, _ = match_intervals_to_catalogue(
        intervals, rc_cat, tolerance_hours=tol_h,
        period_years=period_years, flagged_hours=flagged_h, valid_hours=valid_h,
    )
    res_sir, _ = match_intervals_to_catalogue(
        intervals, sir_cat, tolerance_hours=tol_h,
        period_years=period_years, flagged_hours=flagged_h, valid_hours=valid_h,
    )

    row = {
        "detector": detector_name,
        "label": DETECTOR_LABELS.get(detector_name, detector_name),
        "threshold": round(float(threshold), 5),
        "flagged_pct": res_all["flagged_pct"],
        "flagged_hours_per_year": res_all["flagged_hours_per_year"],
        "n_intervals": res_all["n_detected"],
        "intervals_per_year": round(res_all["n_detected"] / max(period_years, 1e-6), 2),
        "median_duration_h": round(float(intervals["duration_hours"].median()), 1) if len(intervals) else 0.0,
        "rc_icme_recall": res_rc["event_recall"],
        "rc_icme_matched": f"{res_rc['n_matched']}/{res_rc['n_catalogue']}",
        "sir_recall": res_sir["event_recall"],
        "sir_matched": f"{res_sir['n_matched']}/{res_sir['n_catalogue']}",
        "all_cat_recall": res_all["event_recall"],
        "all_cat_match_rate": res_all["catalogue_match_rate"],
        "all_cat_f1_proxy": res_all["event_f1_proxy"],
        "unmatched_per_year": res_all["unmatched_per_year"],
        "median_iou_all": res_all["median_iou"],
        "median_onset_err_h": res_all["median_onset_error_h"],
    }
    return row, intervals


def _plot_comparison_and_agreement(
    val_df: pd.DataFrame, test_df: pd.DataFrame, jaccard_df: pd.DataFrame, out_path: Path
) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.2), gridspec_kw={"width_ratios": [1.3, 1.0]}, dpi=180)
    fig.patch.set_facecolor("white")

    labels = val_df["label"].tolist()
    x = np.arange(len(labels))
    w = 0.25

    ax1.bar(x - w, val_df["rc_icme_recall"] * 100, width=w, label="RC ICME Recall (Val 2017–18)", color="#1f77b4")
    ax1.bar(x, val_df["sir_recall"] * 100, width=w, label="SIR Recall (Val 2017–18)", color="#e67e22")
    ax1.bar(x + w, test_df["all_cat_recall"] * 100, width=w, label="All Cat. Recall (Test 2019–20)", color="#2ca02c")

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=24, ha="right", fontsize=8.8)
    ax1.set_ylabel("Event Recall (%)", fontsize=9.5)
    ax1.set_ylim(0, 105)
    ax1.set_title("Event-Level Catalogue Recovery at Matched 5% Alert Budget", fontsize=10.5, fontweight="bold")
    ax1.legend(fontsize=8.2, loc="upper right", frameon=True)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)

    # Right: Pairwise Jaccard Agreement Matrix
    short_labels = [DETECTOR_LABELS.get(c, c) for c in jaccard_df.columns]
    im = ax2.imshow(jaccard_df.values, cmap="YlGnBu", vmin=0.0, vmax=1.0)
    ax2.set_xticks(range(len(short_labels)))
    ax2.set_xticklabels(short_labels, rotation=28, ha="right", fontsize=8.5)
    ax2.set_yticks(range(len(short_labels)))
    ax2.set_yticklabels(short_labels, fontsize=8.5)
    ax2.set_title("Point-Level Detector Agreement (Jaccard Index, 2009–2020)", fontsize=10.2, fontweight="bold")
    for i in range(len(short_labels)):
        for j in range(len(short_labels)):
            v = jaccard_df.values[i, j]
            ax2.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8, color="white" if v > 0.55 else "#111")
    cbar = fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)
    cbar.set_label("Jaccard Similarity", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _plot_sensitivity_and_crosscycle(
    sens_df: pd.DataFrame, cc_df: pd.DataFrame, out_path: Path
) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 4.9), dpi=180)
    fig.patch.set_facecolor("white")

    colors = {
        "rolling_mad": "#1f77b4",
        "global_robust": "#17becf",
        "classical_zscore": "#7f7f7f",
        "isolation_forest": "#d62728",
        "local_outlier_factor": "#9467bd",
        "pca_reconstruction": "#2ca02c",
    }

    # Left: Alert-rate sensitivity curve on Validation
    sub_rate = sens_df[sens_df["experiment"] == "alert_rate_sweep"]
    for det, grp in sub_rate.groupby("detector"):
        grp = grp.sort_values("flagged_pct")
        ax1.plot(
            grp["flagged_pct"], grp["all_cat_recall"] * 100,
            marker="o", linewidth=1.7, label=DETECTOR_LABELS.get(det, det), color=colors.get(det, "#333")
        )
    ax1.set_xlabel("Flagged Hours (% of Valid Validation Hours)", fontsize=9.5)
    ax1.set_ylabel("Combined Catalogue Recall (%)", fontsize=9.5)
    ax1.set_title("Threshold Sensitivity on Validation Set (2017–2018)", fontsize=10.5, fontweight="bold")
    ax1.legend(fontsize=8, loc="lower right", frameon=True)
    ax1.grid(alpha=0.35, linestyle="--")

    # Right: Cross-cycle blocked leave-2-years-out sensitivity
    for det in ["rolling_mad", "global_robust", "isolation_forest", "pca_reconstruction"]:
        sub = cc_df[cc_df["detector"] == det]
        ax2.plot(
            sub["fold"], sub["all_cat_recall"] * 100,
            marker="s", linewidth=1.8, label=DETECTOR_LABELS.get(det, det), color=colors.get(det, "#333")
        )
    ax2.set_xlabel("Held-Out 2-Year Solar Cycle Block (31-Day Purge Gaps)", fontsize=9.5)
    ax2.set_ylabel("Combined Catalogue Recall (%)", fontsize=9.5)
    ax2.set_title("Cross-Cycle Generalization Across Solar Cycle 24", fontsize=10.5, fontweight="bold")
    ax2.legend(fontsize=8.2, loc="upper left", frameon=True)
    ax2.grid(alpha=0.35, linestyle="--")

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def run_detection_pipeline() -> None:
    paths = get_paths()
    study_cfg = load_study_config()
    det_cfg = load_detectors_config()

    df = pd.read_parquet(paths["processed"] / "solar_wind_features.parquet")
    cat_df = pd.read_parquet(paths["processed"] / "reference_catalogues.parquet")

    train_mask = df["split"] == "train"
    val_mask = df["split"] == "validation"
    test_mask = df["split"] == "test"

    tol_h = float(study_cfg["evaluation"]["matching_tolerance_hours"])
    min_dur = int(det_cfg["intervalization"]["min_duration_hours"])
    max_gap = int(det_cfg["intervalization"]["max_gap_bridge_hours"])
    target_frac = float(det_cfg["ml_detectors"]["primary_target_flag_fraction"])
    seed = int(study_cfg["project"]["random_seed"])

    print("[detection] Computing statistical baselines (Rolling MAD, Global Robust, Classical Z)...")
    s_rmad, dom_rmad = compute_rolling_mad_score(df, window_hours=648)
    s_grob, grob_params = fit_and_score_global_robust(df, train_mask)
    s_cz, cz_params = fit_and_score_classical_zscore(df, train_mask)

    df["score_rolling_mad"] = s_rmad
    df["dominant_param_rmad"] = dom_rmad
    df["score_global_robust"] = s_grob
    df["score_classical_zscore"] = s_cz

    print("[detection] Fitting multivariate unsupervised models on Train (2009-2016) only...")
    ml_cols = get_ml_feature_columns()
    ml_scores, ml_meta = fit_and_score_multivariate(df, ml_cols, train_mask, random_seed=seed, include_lof=True)
    for k, s in ml_scores.items():
        df[f"score_{k}"] = s
    print("     ML runtimes (s):", ml_meta["runtimes_sec"])

    # Calibrate operating thresholds strictly on Validation (2017-2018) at matched 5% alert budget
    detectors = [
        "rolling_mad",
        "global_robust",
        "classical_zscore",
        "isolation_forest",
        "local_outlier_factor",
        "pca_reconstruction",
    ]
    thresholds: dict[str, float] = {}
    for det in detectors:
        val_scores = df.loc[val_mask, f"score_{det}"].dropna()
        thresholds[det] = float(val_scores.quantile(1.0 - target_frac))
        df[f"flag_{det}"] = df[f"score_{det}"] >= thresholds[det]

    # Consensus detector vote count (0..6) and consensus flag (>= 3 detectors agree)
    flag_cols = {det: f"flag_{det}" for det in detectors}
    df["detector_vote_count"] = sum(df[c].fillna(False).astype(int) for c in flag_cols.values())
    df["flag_consensus_3of6"] = df["detector_vote_count"] >= 3

    # Evaluate all 6 detectors on Validation (2017-2018) and Held-out Test (2019-2020)
    df_val = df[val_mask].reset_index(drop=True)
    df_test = df[test_mask].reset_index(drop=True)
    cat_val = _filter_catalogues_to_split(cat_df, df_val)
    cat_test = _filter_catalogues_to_split(cat_df, df_test)

    val_rows, test_rows = [], []
    for det in detectors:
        vr, _ = _evaluate_detector_on_split(
            df_val, cat_val, f"score_{det}", thresholds[det], det, min_dur, max_gap, tol_h
        )
        tr, _ = _evaluate_detector_on_split(
            df_test, cat_test, f"score_{det}", thresholds[det], det, min_dur, max_gap, tol_h
        )
        val_rows.append(vr)
        test_rows.append(tr)

    val_comp_df = pd.DataFrame(val_rows)
    test_comp_df = pd.DataFrame(test_rows)
    val_comp_df.to_csv(paths["tables"] / "model_comparison_validation.csv", index=False)
    test_comp_df.to_csv(paths["tables"] / "model_comparison_test.csv", index=False)

    # Pairwise Jaccard agreement matrix
    jaccard_df = compute_point_agreement_matrix(df, flag_cols)
    jaccard_df.to_csv(paths["outputs"] / "detector_agreement_matrix.csv")

    # Sensitivity studies on Validation (2017-2018) only
    print("[detection] Running sensitivity & ablation studies on Validation (2017-2018)...")
    sens_rows: list[dict[str, Any]] = []
    # (a) Alert-rate sweep (2%, 5%, 8%, 10%)
    for frac in det_cfg["ml_detectors"]["target_flag_fractions"]:
        for det in detectors:
            th = float(df_val[f"score_{det}"].dropna().quantile(1.0 - float(frac)))
            r, _ = _evaluate_detector_on_split(df_val, cat_val, f"score_{det}", th, det, min_dur, max_gap, tol_h)
            r["experiment"] = "alert_rate_sweep"
            r["setting"] = f"target_{int(round(frac*100))}pct"
            sens_rows.append(r)

    # (b) Rolling MAD window sensitivity (168h, 336h, 648h)
    for w_h in det_cfg["statistical_detectors"]["rolling_mad"]["sensitivity_windows"]:
        s_w, _ = compute_rolling_mad_score(df, window_hours=int(w_h))
        df_val_tmp = df_val.copy()
        df_val_tmp["score_tmp"] = s_w.loc[val_mask].to_numpy()
        th = float(df_val_tmp["score_tmp"].dropna().quantile(1.0 - target_frac))
        r, _ = _evaluate_detector_on_split(df_val_tmp, cat_val, "score_tmp", th, "rolling_mad", min_dur, max_gap, tol_h)
        r["experiment"] = "rolling_window_sweep"
        r["setting"] = f"window_{w_h}h"
        sens_rows.append(r)

    # (c) Intervalization (min_duration, max_gap_bridge) sensitivity on Isolation Forest
    for md in det_cfg["intervalization"]["sensitivity_min_durations"]:
        for mg in det_cfg["intervalization"]["sensitivity_max_gaps"]:
            r, _ = _evaluate_detector_on_split(
                df_val, cat_val, "score_isolation_forest", thresholds["isolation_forest"],
                "isolation_forest", int(md), int(mg), tol_h
            )
            r["experiment"] = "intervalization_sweep"
            r["setting"] = f"minDur{md}h_gap{mg}h"
            sens_rows.append(r)

    sens_df = pd.DataFrame(sens_rows)
    sens_df.to_csv(paths["tables"] / "sensitivity_study.csv", index=False)

    # Feature ablation study on Validation (Isolation Forest)
    ablation_sets = {
        "full_18_features": ml_cols,
        "core_5_only": get_raw_core_feature_columns(),
        "no_v_sw": [c for c in ml_cols if "v_sw" not in c and "e_y" not in c and "t_ratio" not in c],
        "no_n_p": [c for c in ml_cols if "n_p" not in c],
        "no_t_p": [c for c in ml_cols if "t_p" not in c and "t_ratio" not in c],
        "no_b_mag": [c for c in ml_cols if "b_mag" not in c],
        "no_b_z": [c for c in ml_cols if "b_z" not in c and "bz_" not in c and "e_y" not in c],
    }
    ab_rows = []
    for ab_name, cols in ablation_sets.items():
        sc_dict, _ = fit_and_score_multivariate(df, cols, train_mask, random_seed=seed, include_lof=False)
        df_val_ab = df_val.copy()
        df_val_ab["score_ab"] = sc_dict["isolation_forest"].loc[val_mask].to_numpy()
        th = float(df_val_ab["score_ab"].dropna().quantile(1.0 - target_frac))
        r, _ = _evaluate_detector_on_split(df_val_ab, cat_val, "score_ab", th, "isolation_forest", min_dur, max_gap, tol_h)
        r["ablation"] = ab_name
        r["n_features"] = len(cols)
        ab_rows.append(r)
    ab_df = pd.DataFrame(ab_rows)
    ab_df.to_csv(paths["tables"] / "ablation_study.csv", index=False)

    # Cross-cycle blocked leave-two-years-out sensitivity (2009-2018 + held-out 2019-2020)
    print("[detection] Running blocked leave-two-years-out cross-cycle validation...")
    folds = [(2009, 2010), (2011, 2012), (2013, 2014), (2015, 2016), (2017, 2018)]
    cc_rows = []
    for y0, y1 in folds:
        f_start = pd.Timestamp(f"{y0}-01-01T00:00:00Z")
        f_end = pd.Timestamp(f"{y1}-12-31T23:00:00Z")
        purge = pd.Timedelta(days=31)
        eval_m = (df["timestamp_utc"] >= f_start) & (df["timestamp_utc"] <= f_end)
        # Train on all non-test years outside [f_start - 31d, f_end + 31d]
        tr_m = (df["year"] <= 2018) & ((df["timestamp_utc"] < f_start - purge) | (df["timestamp_utc"] > f_end + purge))

        sc_g, _ = fit_and_score_global_robust(df, tr_m)
        sc_ml, _ = fit_and_score_multivariate(df, ml_cols, tr_m, random_seed=seed, include_lof=False)

        df_eval = df[eval_m].copy().reset_index(drop=True)
        df_eval["score_g_fold"] = sc_g.loc[eval_m].to_numpy()
        df_eval["score_if_fold"] = sc_ml["isolation_forest"].loc[eval_m].to_numpy()
        df_eval["score_pca_fold"] = sc_ml["pca_reconstruction"].loc[eval_m].to_numpy()
        cat_eval = _filter_catalogues_to_split(cat_df, df_eval)

        for det_name, col_eval, col_tr in [
            ("rolling_mad", "score_rolling_mad", df.loc[tr_m, "score_rolling_mad"]),
            ("global_robust", "score_g_fold", sc_g.loc[tr_m]),
            ("isolation_forest", "score_if_fold", sc_ml["isolation_forest"].loc[tr_m]),
            ("pca_reconstruction", "score_pca_fold", sc_ml["pca_reconstruction"].loc[tr_m]),
        ]:
            th_fold = float(col_tr.dropna().quantile(1.0 - target_frac))
            r, _ = _evaluate_detector_on_split(df_eval, cat_eval, col_eval, th_fold, det_name, min_dur, max_gap, tol_h)
            r["fold"] = f"{y0}-{y1}"
            cc_rows.append(r)

    cc_df = pd.DataFrame(cc_rows)
    cc_df.to_csv(paths["tables"] / "cross_cycle_validation.csv", index=False)

    # Save scored dataset and metadata
    scored_path = paths["processed"] / "solar_wind_scored.parquet"
    df.to_parquet(scored_path, index=False)

    meta_out = {
        "thresholds_calibrated_on_validation_5pct": thresholds,
        "global_robust_train_params": grob_params,
        "classical_zscore_train_params": cz_params,
        "ml_metadata": ml_meta,
    }
    (paths["outputs"] / "detector_metadata.json").write_text(json.dumps(meta_out, indent=2), encoding="utf-8")

    # Figures
    _plot_comparison_and_agreement(
        val_comp_df, test_comp_df, jaccard_df,
        paths["figures"] / "fig04_detector_comparison_agreement.png",
    )
    _plot_sensitivity_and_crosscycle(
        sens_df, cc_df,
        paths["figures"] / "fig05_threshold_sensitivity_ablation.png",
    )

    print("[detection] Complete!")
    print("\n--- Validation (2017-2018) ---")
    print(val_comp_df[["label", "flagged_pct", "n_intervals", "rc_icme_recall", "sir_recall", "all_cat_recall", "all_cat_match_rate"]].to_string(index=False))
    print("\n--- Held-out Test (2019-2020) ---")
    print(test_comp_df[["label", "flagged_pct", "n_intervals", "rc_icme_recall", "sir_recall", "all_cat_recall", "all_cat_match_rate"]].to_string(index=False))


if __name__ == "__main__":
    run_detection_pipeline()
