"""Solar Wind Event Explorer — Interactive Scientific Application.

Run locally with:
    streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
TABLES_DIR = PROJECT_ROOT / "reports" / "tables"
RAW_DIR = PROJECT_ROOT / "data" / "raw"

# Colorblind-aware scientific palette (Okabe-Ito inspired)
PARAM_COLORS = {
    "v_sw": "#0072B2",
    "n_p": "#009E73",
    "t_p": "#D55E00",
    "b_mag": "#CC79A7",
    "b_z_gsm": "#E69F00",
    "dst_nt": "#1F2937",
}

DETECTOR_LABELS = {
    "rolling_mad": "Causal Rolling MAD (27 d) [Statistical]",
    "global_robust": "Global Robust Modified Z [Statistical]",
    "classical_zscore": "Classical Z-Score (Mean/SD) [Statistical]",
    "isolation_forest": "Isolation Forest [Multivariate ML]",
    "local_outlier_factor": "Local Outlier Factor [Multivariate ML]",
    "pca_reconstruction": "PCA Reconstruction Error [Multivariate ML]",
}

GRADE_COLORS = {
    "Catalogue matched": "#0072B2",
    "Signature consistent": "#E69F00",
    "Ambiguous / mixed": "#CC79A7",
    "No support found": "#6B7280",
}

st.set_page_config(
    page_title="Solar Wind Event Explorer",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Subtle scientific UI styling
st.markdown(
    """
    <style>
    .block-container { padding-top: 1.6rem; padding-bottom: 2.2rem; }
    [data-testid="stMetric"] {
        background-color: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 8px;
        padding: 12px 14px;
    }
    [data-testid="stMetricLabel"] { font-size: 0.85rem; color: #475569; }
    [data-testid="stMetricValue"] { font-size: 1.55rem; color: #0F172A; }
    h1 { letter-spacing: -0.015em; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner="Loading hourly solar-wind observations...")
def load_scored_data() -> pd.DataFrame:
    fpath = PROCESSED_DIR / "solar_wind_scored.parquet"
    if fpath.exists():
        df = pd.read_parquet(fpath)
    else:
        df = pd.read_csv(PROJECT_ROOT / "data" / "sample" / "sample_2017_sep.csv")
        df["timestamp_utc"] = pd.to_datetime(df["timestamp_utc"], utc=True)
    return df


@st.cache_data
def load_event_catalogue() -> pd.DataFrame:
    fpath = OUTPUTS_DIR / "anomalous_intervals.parquet"
    if fpath.exists():
        return pd.read_parquet(fpath)
    return pd.DataFrame()


@st.cache_data
def load_reference_catalogues() -> pd.DataFrame:
    fpath = PROCESSED_DIR / "reference_catalogues.parquet"
    if fpath.exists():
        return pd.read_parquet(fpath)
    return pd.DataFrame()


@st.cache_data
def load_all_detector_intervals() -> pd.DataFrame:
    fpath = OUTPUTS_DIR / "intervals_all_detectors.parquet"
    if fpath.exists():
        return pd.read_parquet(fpath)
    return pd.DataFrame()


@st.cache_data
def load_json(path: Path) -> dict | list:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {}


@st.cache_data
def load_csv(path: Path) -> pd.DataFrame:
    if path.exists():
        return pd.read_csv(path)
    return pd.DataFrame()


def build_synchronized_plot(
    sub_df: pd.DataFrame,
    intervals_df: pd.DataFrame | None = None,
    compare_intervals_df: pd.DataFrame | None = None,
    cat_df: pd.DataFrame | None = None,
    detector_col: str | None = None,
    compare_detector_col: str | None = None,
    primary_label: str = "Primary Detector",
    compare_label: str = "Comparison Detector",
    highlight_interval: tuple[pd.Timestamp, pd.Timestamp] | None = None,
    show_gaps: bool = True,
    title: str = "Synchronized Near-Earth Solar Wind & Geomagnetic Activity (UTC)",
) -> go.Figure:
    """Build synchronized 6-panel Plotly chart (V_sw, N_p, T_p, |B|, B_z GSM, Final Dst)."""
    panels = [
        ("v_sw", "V_sw (km/s)", PARAM_COLORS["v_sw"]),
        ("n_p", "N_p (cm⁻³)", PARAM_COLORS["n_p"]),
        ("t_p", "T_p (K)", PARAM_COLORS["t_p"]),
        ("b_mag", "|B| (nT)", PARAM_COLORS["b_mag"]),
        ("b_z_gsm", "B_z GSM (nT)", PARAM_COLORS["b_z_gsm"]),
        ("dst_nt", "Final Dst (nT)", PARAM_COLORS["dst_nt"]),
    ]

    fig = make_subplots(
        rows=6,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.025,
        subplot_titles=[p[1] for p in panels],
    )

    ts = sub_df["timestamp_utc"]

    for r_idx, (col, ylabel, color) in enumerate(panels, start=1):
        y = sub_df[col]
        fig.add_trace(
            go.Scatter(
                x=ts,
                y=y,
                mode="lines",
                name=ylabel,
                line={"color": color, "width": 1.65},
                connectgaps=False,  # Never silently bridge missing gaps
                hovertemplate="%{x|%Y-%m-%d %H:%M UTC}<br>" + ylabel + ": %{y:.2f}<extra></extra>",
                showlegend=False,
            ),
            row=r_idx,
            col=1,
        )
        # Overlay point-level flagged markers on V_sw, N_p, |B|, and B_z GSM
        if detector_col and detector_col in sub_df.columns and col in ("v_sw", "n_p", "b_mag", "b_z_gsm"):
            flagged = sub_df[sub_df[detector_col].fillna(False)]
            if len(flagged) > 0:
                fig.add_trace(
                    go.Scatter(
                        x=flagged["timestamp_utc"],
                        y=flagged[col],
                        mode="markers",
                        marker={"color": "#DC2626", "size": 5.0, "symbol": "circle"},
                        name=f"{primary_label} (flagged hour)",
                        legendgroup="primary",
                        showlegend=(r_idx == 1),
                        hovertemplate=f"{primary_label}<br>%{{x|%Y-%m-%d %H:%M UTC}}<br>Value: %{{y:.2f}}<extra></extra>",
                    ),
                    row=r_idx,
                    col=1,
                )

        # Optional secondary detector overlay for direct statistical vs. ML visual comparison
        if compare_detector_col and compare_detector_col in sub_df.columns and col in ("v_sw", "n_p", "b_mag", "b_z_gsm"):
            cmp_flagged = sub_df[sub_df[compare_detector_col].fillna(False)]
            if len(cmp_flagged) > 0:
                fig.add_trace(
                    go.Scatter(
                        x=cmp_flagged["timestamp_utc"],
                        y=cmp_flagged[col],
                        mode="markers",
                        marker={
                            "color": "rgba(13, 148, 136, 0.0)",
                            "size": 7.5,
                            "symbol": "diamond-open",
                            "line": {"color": "#0D9488", "width": 1.4},
                        },
                        name=f"{compare_label} (flagged hour)",
                        legendgroup="compare",
                        showlegend=(r_idx == 1),
                        hovertemplate=f"{compare_label}<br>%{{x|%Y-%m-%d %H:%M UTC}}<br>Value: %{{y:.2f}}<extra></extra>",
                    ),
                    row=r_idx,
                    col=1,
                )

        if col == "b_z_gsm":
            fig.add_hline(y=0, line_dash="dash", line_color="#6B7280", line_width=0.9, row=r_idx, col=1)
        if col == "dst_nt":
            fig.add_hline(y=-50, line_dash="dash", line_color="#E69F00", line_width=1.0, row=r_idx, col=1)
            fig.add_hline(y=-100, line_dash="dot", line_color="#DC2626", line_width=1.1, row=r_idx, col=1)

        fig.update_yaxes(title_text=ylabel, row=r_idx, col=1, title_font={"size": 11}, gridcolor="#F1F5F9")

    # Shade missing core-5 data gaps explicitly
    if show_gaps and "core5_complete" in sub_df.columns:
        missing = ~sub_df["core5_complete"].fillna(False).to_numpy()
        if missing.any():
            padded = np.concatenate(([False], missing, [False]))
            diffs = np.diff(padded.astype(int))
            starts = np.where(diffs == 1)[0]
            ends = np.where(diffs == -1)[0] - 1
            for s_i, e_i in zip(starts[:60], ends[:60]):
                fig.add_vrect(
                    x0=ts.iloc[s_i],
                    x1=ts.iloc[e_i] + pd.Timedelta(hours=1),
                    fillcolor="rgba(156, 163, 175, 0.28)",
                    line_width=0,
                    layer="below",
                )

    # Shade primary detected anomalous intervals
    if intervals_df is not None and len(intervals_df) > 0:
        for _, iv in intervals_df.head(80).iterrows():
            fig.add_vrect(
                x0=iv["start_utc"],
                x1=iv["end_utc"],
                fillcolor="rgba(220, 38, 38, 0.11)",
                line_color="rgba(220, 38, 38, 0.35)",
                line_width=0.8,
                layer="below",
            )

    # Outline secondary comparison intervals (dashed teal) if enabled
    if compare_intervals_df is not None and len(compare_intervals_df) > 0:
        for _, iv in compare_intervals_df.head(80).iterrows():
            fig.add_vrect(
                x0=iv["start_utc"],
                x1=iv["end_utc"],
                fillcolor="rgba(13, 148, 136, 0.06)",
                line_color="rgba(13, 148, 136, 0.55)",
                line_dash="dash",
                line_width=0.9,
                layer="below",
            )

    # Highlight focal event interval in Event Detail view
    if highlight_interval is not None:
        fig.add_vrect(
            x0=highlight_interval[0],
            x1=highlight_interval[1],
            fillcolor="rgba(220, 38, 38, 0.16)",
            line_color="#DC2626",
            line_width=1.4,
            layer="below",
        )

    # Overlay reference catalogue spans (top annotations on panel 1)
    if cat_df is not None and len(cat_df) > 0:
        for _, crow in cat_df.head(40).iterrows():
            etype = str(crow["event_type"])
            c_fill = "rgba(0, 114, 178, 0.10)" if etype == "ICME" else "rgba(0, 158, 115, 0.10)"
            c_line = "#0072B2" if etype == "ICME" else "#009E73"
            fig.add_vrect(
                x0=crow["start_utc"],
                x1=crow["end_utc"],
                fillcolor=c_fill,
                line_color=c_line,
                line_dash="dot",
                line_width=1.0,
                row=1,
                col=1,
                annotation_text=f"{etype}",
                annotation_position="top left",
                annotation_font_size=9,
            )

    fig.update_layout(
        title={"text": title, "font": {"size": 15}},
        height=900,
        margin={"l": 70, "r": 25, "t": 75, "b": 45},
        hovermode="x unified",
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.015,
            "xanchor": "left",
            "x": 0.0,
            "font": {"size": 11},
        },
    )
    fig.update_xaxes(title_text="Time (UTC)", row=6, col=1, gridcolor="#F1F5F9")
    return fig


def _overlay_truncation_notes(
    sub_df: pd.DataFrame,
    intervals_df: pd.DataFrame | None,
    cat_df: pd.DataFrame | None,
    show_gaps: bool,
) -> list[str]:
    """Return user-visible notices when overlays exceed display caps."""
    notes: list[str] = []
    if show_gaps and "core5_complete" in sub_df.columns:
        missing = ~sub_df["core5_complete"].fillna(False).to_numpy()
        if missing.any():
            padded = np.concatenate(([False], missing, [False]))
            n_gaps = int((np.diff(padded.astype(int)) == 1).sum())
            if n_gaps > 60:
                notes.append(f"missing-data gaps capped at 60 of {n_gaps}")
    if intervals_df is not None and len(intervals_df) > 80:
        notes.append(f"detected intervals capped at 80 of {len(intervals_df)}")
    if cat_df is not None and len(cat_df) > 40:
        notes.append(f"catalogue overlays capped at 40 of {len(cat_df)}")
    return notes


def main() -> None:
    df = load_scored_data()
    events_df = load_event_catalogue()
    cat_df = load_reference_catalogues()
    all_det_ivs = load_all_detector_intervals()
    qa_report = load_json(OUTPUTS_DIR / "data_quality_report.json")
    dst_assoc = load_json(OUTPUTS_DIR / "dst_association_summary.json")
    manifest = load_json(RAW_DIR / "manifest.json")

    is_full_data = (PROCESSED_DIR / "solar_wind_scored.parquet").exists()

    st.sidebar.title("Solar Wind Event Explorer")
    st.sidebar.caption("Near-Earth OMNI2 Hourly & WDC Kyoto Final Dst (2009–2020 UTC)")
    if not is_full_data:
        st.sidebar.warning("Demo mode: showing September 2017 sample only.")

    page = st.sidebar.radio(
        "Navigation",
        [
            "Overview",
            "Time Explorer",
            "Event Catalogue",
            "Event Detail",
            "Methods Comparison",
            "Data Quality & Provenance",
        ],
    )

    with st.sidebar.expander("Glossary of Physical Terms"):
        st.markdown(
            "- **V_sw (km/s):** Bulk solar-wind proton flow speed.\n"
            "- **N_p (cm⁻³):** Proton number density.\n"
            "- **T_p (K):** Proton kinetic temperature.\n"
            "- **|B| (nT):** Interplanetary magnetic field (IMF) magnitude.\n"
            "- **B_z GSM (nT):** North-south IMF component in Geocentric Solar Magnetospheric coordinates; negative (southward) values favor magnetospheric energy transfer.\n"
            "- **Dst (nT):** Hourly Disturbance Storm Time index (WDC Kyoto Final) tracking Earth's ring current; values ≤ −50 nT indicate moderate geomagnetic storms.\n"
            "- **ICME / SIR / HSS:** Interplanetary Coronal Mass Ejection / Stream Interaction Region / High-Speed Stream."
        )

    # ------------------------------------------------------------------
    # VIEW 1: OVERVIEW
    # ------------------------------------------------------------------
    if page == "Overview":
        st.title("Solar Wind Event Explorer")
        st.markdown(
            "Ambient solar wind fluctuates continuously as fast and slow streams co-rotate past Earth. "
            "This explorer separates statistically unusual departures from that background across "
            "**Solar Cycle 24 (2009–2020 UTC)**, compares six statistical and multivariate unsupervised detectors, "
            "and grades physical and geomagnetic associations without treating an algorithmic flag as a verified physical event."
        )

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Hourly Observations (UTC)", f"{len(df):,}", "2009–2020 (12 yr)")
        c2.metric("Core-5 Completeness", f"{qa_report.get('core5_complete_pct', 0):.2f}%", "Final Dst: 100.0%")
        c3.metric("Detected Intervals (IF)", f"{len(events_df):,}", "Span ≥ 3 h, gap ≤ 3 h")
        if len(events_df) > 0:
            matched_pct = (events_df["evidence_grade"] == "Catalogue matched").mean() * 100.0
            c4.metric("Catalogue-Matched Share", f"{matched_pct:.1f}%", "±12 h tolerance")

        if len(events_df) > 0:
            st.subheader("Evidence-Graded Interval Summary")
            col_tbl, col_fig = st.columns([1.35, 1.0])
            grade_df = (
                events_df.groupby("evidence_grade")
                .agg(
                    Intervals=("event_id", "count"),
                    Median_Duration_h=("duration_hours", "median"),
                    Median_Dst_Min_nT=("dst_min_nt", "median"),
                    Moderate_Storm_Pct=("dst_min_nt", lambda s: round(float((s <= -50).mean() * 100), 1)),
                )
                .reset_index()
                .rename(
                    columns={
                        "evidence_grade": "Evidence Grade",
                        "Median_Duration_h": "Median Duration (h)",
                        "Median_Dst_Min_nT": "Median Min Dst (nT)",
                        "Moderate_Storm_Pct": "Moderate Storm (%)",
                    }
                )
            )
            with col_tbl:
                st.dataframe(grade_df, width="stretch", hide_index=True)

            with col_fig:
                storm_counts = events_df["dst_storm_class"].value_counts()
                storm_order = [
                    "Intense (<= -100 nT)",
                    "Moderate (-100 to -50 nT)",
                    "Weak (-50 to -30 nT)",
                    "Quiet (> -30 nT)",
                ]
                present = [s for s in storm_order if s in storm_counts.index]
                storm_colors = {
                    "Intense (<= -100 nT)": "#DC2626",
                    "Moderate (-100 to -50 nT)": "#E69F00",
                    "Weak (-50 to -30 nT)": "#0072B2",
                    "Quiet (> -30 nT)": "#94A3B8",
                }
                fig_st = go.Figure(
                    go.Bar(
                        x=[int(storm_counts[s]) for s in present],
                        y=present,
                        orientation="h",
                        marker_color=[storm_colors[s] for s in present],
                        text=[int(storm_counts[s]) for s in present],
                        textposition="outside",
                    )
                )
                fig_st.update_layout(
                    title={"text": "Detected Intervals by Dst Storm Class", "font": {"size": 13}},
                    xaxis_title="Number of Intervals",
                    height=220,
                    margin={"l": 10, "r": 30, "t": 35, "b": 30},
                    plot_bgcolor="#FFFFFF",
                    paper_bgcolor="#FFFFFF",
                )
                st.plotly_chart(fig_st, width="stretch")

        if dst_assoc:
            bb = dst_assoc.get("hourly_block_bootstrap_7d", {})
            oos = dst_assoc.get("out_of_sample_val_test", {})
            oos_text = ""
            if oos:
                oos_text = (
                    f" Restricting strictly to **out-of-sample Validation + Test (2017–2020, {oos.get('n_week_blocks')} weeks)**, "
                    f"flagged hours average **{oos.get('flagged_mean_dst_nt')} nT** vs. **{oos.get('unflagged_mean_dst_nt')} nT** "
                    f"(difference **{oos.get('mean_diff_nt')} nT**, 95% CI {oos.get('mean_diff_95ci_nt')}; "
                    f"storm relative risk **{oos.get('storm_relative_risk')}×**, 95% CI {oos.get('storm_relative_risk_95ci')})."
                )
            st.info(
                f"**Geomagnetic Association (7-Day Block Bootstrap, n={bb.get('n_resamples', 1000)}):** "
                f"Across 2009–2020, hours flagged by Isolation Forest have a mean Final Dst of **{bb.get('flagged_mean_dst_nt')} nT** "
                f"versus **{bb.get('unflagged_mean_dst_nt')} nT** during unflagged hours "
                f"(difference **{bb.get('mean_diff_nt')} nT**, 95% CI {bb.get('mean_diff_95ci_nt')}). "
                f"Moderate storm prevalence (Dst ≤ −50 nT) is **{bb.get('storm_relative_risk')}×** higher during flagged hours "
                f"(95% CI {bb.get('storm_relative_risk_95ci')}).{oos_text} "
                f"*Association indicates temporal co-occurrence, not proof of causation.*"
            )

        st.subheader("Methodological Notes")
        st.markdown(
            "- **No fabricated observations:** Missing OMNI2 fill codes are preserved as `NaN` and shaded explicitly in plots; missing Dst is never replaced with zero.\n"
            "- **Strict temporal integrity:** All rolling features use causal trailing windows; scalers and models are fitted solely on Train (2009–2016), calibrated on Validation (2017–2018), and evaluated once on Held-out Test (2019–2020) across 31-day purge gaps.\n"
            "- **Open-world catalogue interpretation:** Unmatched intervals are labeled *unknown / unmatched*, never assumed to be verified false positives."
        )

    # ------------------------------------------------------------------
    # VIEW 2: TIME EXPLORER
    # ------------------------------------------------------------------
    elif page == "Time Explorer":
        st.title("Time Explorer — Synchronized Solar Wind & Dst")
        st.caption(
            "All timestamps are UTC. Grey shading marks missing OMNI2 core-5 gaps (never interpolated). "
            "Use the secondary detector selector to compare statistical and multivariate ML flags directly."
        )

        presets = {
            "March 2015 St. Patrick's Day Storm (2015-03-14 to 2015-03-23)": ("2015-03-14", "2015-03-23"),
            "September 2017 Compound ICME Storm (2017-09-04 to 2017-09-14)": ("2017-09-04", "2017-09-14"),
            "August 2018 Geomagnetic Storm (2018-08-22 to 2018-08-31)": ("2018-08-22", "2018-08-31"),
            "June 2015 Multi-ICME Sequence (2015-06-20 to 2015-06-28)": ("2015-06-20", "2015-06-28"),
            "Held-Out Test Example: May 2019 (2019-05-08 to 2019-05-20)": ("2019-05-08", "2019-05-20"),
        }
        col_a, col_b, col_c = st.columns([1.8, 1.4, 1.4])
        preset_choice = col_a.selectbox("Quick-Jump Event Window", ["Custom Range"] + list(presets.keys()), index=2)
        det_choice = col_b.selectbox(
            "Primary Detector Overlay (Red)",
            list(DETECTOR_LABELS.keys()),
            index=3,
            format_func=lambda k: DETECTOR_LABELS[k],
        )
        cmp_options = ["none"] + [k for k in DETECTOR_LABELS.keys() if k != det_choice]
        cmp_choice = col_c.selectbox(
            "Compare With Secondary Detector (Teal)",
            cmp_options,
            index=1,  # Defaults to Causal Rolling MAD (27 d) for instant Statistical vs. ML contrast
            format_func=lambda k: "None" if k == "none" else DETECTOR_LABELS[k],
        )

        min_d = df["timestamp_utc"].min().date()
        max_d = df["timestamp_utc"].max().date()
        if preset_choice != "Custom Range":
            d0 = pd.Timestamp(presets[preset_choice][0]).date()
            d1 = pd.Timestamp(presets[preset_choice][1]).date()
        else:
            d0, d1 = pd.Timestamp("2017-09-04").date(), pd.Timestamp("2017-09-14").date()

        c_d1, c_d2, c_opt1, c_opt2 = st.columns([1.3, 1.3, 1.0, 1.0])
        start_date = c_d1.date_input("Start Date (UTC)", value=max(d0, min_d), min_value=min_d, max_value=max_d)
        end_date = c_d2.date_input("End Date (UTC)", value=min(d1, max_d), min_value=min_d, max_value=max_d)
        show_cats = c_opt1.checkbox("Show Reference Catalogues", value=True)
        show_gaps = c_opt2.checkbox("Shade Missing Data Gaps", value=True)

        if start_date > end_date:
            st.error("Start date must be on or before end date.")
            return

        t0 = pd.Timestamp(start_date, tz="UTC")
        t1 = pd.Timestamp(end_date, tz="UTC") + pd.Timedelta(hours=23)
        if (t1 - t0).days > 120:
            st.warning("Showing >120 days at hourly resolution may slow browser rendering; consider zooming to ≤ 60 days.")

        sub = df[(df["timestamp_utc"] >= t0) & (df["timestamp_utc"] <= t1)]
        sub_ivs = (
            all_det_ivs[
                (all_det_ivs["detector"] == det_choice)
                & (all_det_ivs["end_utc"] >= t0)
                & (all_det_ivs["start_utc"] <= t1)
            ]
            if len(all_det_ivs) > 0
            else None
        )
        cmp_ivs = (
            all_det_ivs[
                (all_det_ivs["detector"] == cmp_choice)
                & (all_det_ivs["end_utc"] >= t0)
                & (all_det_ivs["start_utc"] <= t1)
            ]
            if (cmp_choice != "none" and len(all_det_ivs) > 0)
            else None
        )
        sub_cats = (
            cat_df[(cat_df["end_utc"] >= t0) & (cat_df["start_utc"] <= t1)]
            if (show_cats and len(cat_df) > 0)
            else None
        )

        title_suffix = f"{DETECTOR_LABELS[det_choice]}"
        if cmp_choice != "none":
            title_suffix += f" vs. {DETECTOR_LABELS[cmp_choice]}"

        fig = build_synchronized_plot(
            sub,
            intervals_df=sub_ivs,
            compare_intervals_df=cmp_ivs,
            cat_df=sub_cats,
            detector_col=f"flag_{det_choice}",
            compare_detector_col=f"flag_{cmp_choice}" if cmp_choice != "none" else None,
            primary_label=DETECTOR_LABELS[det_choice],
            compare_label=DETECTOR_LABELS.get(cmp_choice, ""),
            show_gaps=show_gaps,
            title=f"Solar Wind & Final Dst ({start_date} to {end_date} UTC) — {title_suffix}",
        )
        st.plotly_chart(fig, width="stretch")
        trunc_notes = _overlay_truncation_notes(sub, sub_ivs, sub_cats, show_gaps)
        if trunc_notes:
            st.caption("Overlay cap applied for smooth rendering (" + "; ".join(trunc_notes) + "). Zoom into a shorter window to view all overlays.")

    # ------------------------------------------------------------------
    # VIEW 3: EVENT CATALOGUE
    # ------------------------------------------------------------------
    elif page == "Event Catalogue":
        st.title("Detected Anomalous Interval Catalogue")
        st.markdown(
            "Continuous intervals merged from the primary **Isolation Forest** detector "
            "(5% validation-calibrated operating point; minimum bridged span 3 h; maximum gap bridge 3 h). "
            "Each interval carries explicit evidence grades, detector agreement counts, maximum parameter values, and Dst geomagnetic context."
        )
        if len(events_df) == 0:
            st.warning("No interval catalogue found. Run `python -m solarwind.interpretation.catalogue`.")
            return

        f1, f2, f3, f4 = st.columns(4)
        splits = f1.multiselect("Dataset Split", sorted(events_df["split"].unique()), default=sorted(events_df["split"].unique()))
        grades = f2.multiselect("Evidence Grade", list(GRADE_COLORS.keys()), default=list(GRADE_COLORS.keys()))
        storms = f3.multiselect("Dst Storm Class", sorted(events_df["dst_storm_class"].unique()), default=sorted(events_df["dst_storm_class"].unique()))
        min_votes = f4.slider("Min. Detectors Agreeing (of 6)", 1, 6, 1)

        filt = events_df[
            events_df["split"].isin(splits)
            & events_df["evidence_grade"].isin(grades)
            & events_df["dst_storm_class"].isin(storms)
            & (events_df["n_detectors_flagged"] >= min_votes)
        ].copy()

        st.write(f"Showing **{len(filt):,}** of **{len(events_df):,}** intervals.")

        display_cols = [
            "event_id", "split", "start_utc", "end_utc", "duration_hours",
            "evidence_grade", "physical_context", "n_detectors_flagged",
            "v_sw_max_kms", "n_p_max_cm3", "t_p_max_k", "b_mag_max_nt", "b_z_min_nt",
            "dst_min_nt", "dst_storm_class", "rc_match_id", "ng_match_id",
        ]
        col_cfg = {
            "event_id": st.column_config.TextColumn("Event ID"),
            "split": st.column_config.TextColumn("Split"),
            "start_utc": st.column_config.DatetimeColumn("Start (UTC)", format="YYYY-MM-DD HH:mm"),
            "end_utc": st.column_config.DatetimeColumn("End (UTC)", format="YYYY-MM-DD HH:mm"),
            "duration_hours": st.column_config.NumberColumn("Duration (h)", format="%d"),
            "evidence_grade": st.column_config.TextColumn("Evidence Grade"),
            "physical_context": st.column_config.TextColumn("Physical Context"),
            "n_detectors_flagged": st.column_config.NumberColumn("Votes (/6)", format="%d"),
            "v_sw_max_kms": st.column_config.NumberColumn("Max V_sw (km/s)", format="%.0f"),
            "n_p_max_cm3": st.column_config.NumberColumn("Max N_p (cm⁻³)", format="%.1f"),
            "t_p_max_k": st.column_config.NumberColumn("Max T_p (K)", format="%.0f"),
            "b_mag_max_nt": st.column_config.NumberColumn("Max |B| (nT)", format="%.1f"),
            "b_z_min_nt": st.column_config.NumberColumn("Min B_z (nT)", format="%.1f"),
            "dst_min_nt": st.column_config.NumberColumn("Min Dst (nT)", format="%.0f"),
            "dst_storm_class": st.column_config.TextColumn("Dst Storm Class"),
            "rc_match_id": st.column_config.TextColumn("RC ICME Match"),
            "ng_match_id": st.column_config.TextColumn("Nguyen Match"),
        }
        st.dataframe(
            filt[display_cols],
            width="stretch",
            hide_index=True,
            height=480,
            column_config=col_cfg,
        )

        csv_bytes = filt.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download Filtered Catalogue (CSV)",
            data=csv_bytes,
            file_name="solar_wind_anomalous_intervals_filtered.csv",
            mime="text/csv",
        )

    # ------------------------------------------------------------------
    # VIEW 4: EVENT DETAIL
    # ------------------------------------------------------------------
    elif page == "Event Detail":
        st.title("Event Detail & Contextual Inspection")
        if len(events_df) == 0:
            st.warning("No event catalogue available.")
            return

        default_idx = int(events_df["dst_min_nt"].idxmin()) if events_df["dst_min_nt"].notna().any() else 0
        labels = [
            f"{r.event_id} | {r.start_utc.strftime('%Y-%m-%d %H:%M UTC')} | {r.evidence_grade} | Dst_min={r.dst_min_nt} nT"
            for r in events_df.itertuples()
        ]
        sel_i = st.selectbox("Select Anomalous Interval", range(len(labels)), index=default_idx, format_func=lambda i: labels[i])
        ev = events_df.iloc[sel_i]

        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("Duration", f"{ev['duration_hours']} h", f"Coverage {ev['core5_coverage_pct']}%")
        k2.metric("Max V_sw", f"{ev['v_sw_max_kms']:.0f} km/s", f"Med {ev['v_sw_median_kms']:.0f}")
        k3.metric("Max |B| / Min B_z", f"{ev['b_mag_max_nt']:.1f} nT", f"B_z {ev['b_z_min_nt']:.1f} nT")
        k4.metric("Min Final Dst", f"{ev['dst_min_nt']:.0f} nT", f"ΔDst {ev['dst_delta_nt']:.0f} nT")
        k5.metric("Detector Votes", f"{ev['n_detectors_flagged']} / 6", ev["evidence_grade"])

        w0 = ev["start_utc"] - pd.Timedelta(hours=24)
        w1 = ev["end_utc"] + pd.Timedelta(hours=36)
        sub = df[(df["timestamp_utc"] >= w0) & (df["timestamp_utc"] <= w1)]
        sub_cats = cat_df[(cat_df["end_utc"] >= w0) & (cat_df["start_utc"] <= w1)] if len(cat_df) > 0 else None

        fig = build_synchronized_plot(
            sub,
            cat_df=sub_cats,
            detector_col="flag_isolation_forest",
            primary_label="Isolation Forest [Multivariate ML]",
            highlight_interval=(ev["start_utc"], ev["end_utc"]),
            show_gaps=True,
            title=f"Event Context: {ev['event_id']} ({ev['start_utc'].strftime('%Y-%m-%d %H:%M')} to {ev['end_utc'].strftime('%Y-%m-%d %H:%M UTC')})",
        )
        st.plotly_chart(fig, width="stretch")

        st.subheader("Event Diagnostic Summary")
        col_l, col_r = st.columns(2)
        with col_l:
            st.markdown(
                f"- **Evidence Grade:** `{ev['evidence_grade']}`\n"
                f"- **Physical Context:** {ev['physical_context']}\n"
                f"- **Richardson & Cane Match:** `{ev['rc_match_id']}` (onset sep: `{ev['rc_onset_sep_h']} h`)\n"
                f"- **Nguyen et al. (2025) Match:** `{ev['ng_match_id']}` (`{ev['ng_match_type']}`, onset sep: `{ev['ng_onset_sep_h']} h`)\n"
                f"- **Detectors Flagging Interval:** `{ev['detectors_flagged']}` ({ev['n_detectors_flagged']}/6)"
            )
        with col_r:
            st.markdown(
                f"- **Peak / Median V_sw:** `{ev['v_sw_max_kms']:.1f}` / `{ev['v_sw_median_kms']:.1f} km/s`\n"
                f"- **Peak / Median N_p:** `{ev['n_p_max_cm3']:.2f}` / `{ev['n_p_median_cm3']:.2f} cm⁻³`\n"
                f"- **Peak |B| / Min B_z (GSM):** `{ev['b_mag_max_nt']:.2f}` / `{ev['b_z_min_nt']:.2f} nT`\n"
                f"- **Pre-event 24h Median Dst:** `{ev['dst_pre24_median_nt']} nT` | **Min Dst:** `{ev['dst_min_nt']} nT` (`ΔDst = {ev['dst_delta_nt']} nT`)\n"
                f"- **Lag to Dst Minimum:** `{ev['dst_lag_from_start_h']} h` | **Prior Storm / Interval (≤48 h):** `{ev['overlaps_prior_storm_48h']}`"
            )

    # ------------------------------------------------------------------
    # VIEW 5: METHODS COMPARISON
    # ------------------------------------------------------------------
    elif page == "Methods Comparison":
        st.title("Methods Comparison & Blocked Validation")
        st.markdown(
            "All models were fitted strictly on **Train (2009–2016)**, calibrated to a matched **5.0% flagged-hour budget** "
            "on **Validation (2017–2018)**, and evaluated once on **Held-out Test (2019–2020)** across 31-day purge gaps."
        )

        val_df = load_csv(TABLES_DIR / "model_comparison_validation.csv")
        test_df = load_csv(TABLES_DIR / "model_comparison_test.csv")
        jacc_df = load_csv(OUTPUTS_DIR / "detector_agreement_matrix.csv")
        ab_df = load_csv(TABLES_DIR / "ablation_study.csv")
        cc_df = load_csv(TABLES_DIR / "cross_cycle_validation.csv")
        sens_df = load_csv(TABLES_DIR / "sensitivity_study.csv")

        tab1, tab2, tab3, tab4, tab5 = st.tabs([
            "Validation vs Held-Out Test",
            "Detector Agreement",
            "Threshold Sensitivity",
            "Feature Ablation",
            "Cross-Cycle Stability",
        ])
        with tab1:
            st.subheader("Validation Set (2017–2018, Calibration Split)")
            st.dataframe(val_df, width="stretch", hide_index=True)
            st.subheader("Held-Out Test Set (2019–2020, Untouched Until Final Evaluation)")
            st.dataframe(test_df, width="stretch", hide_index=True)
            st.caption("Note: 'all_cat_match_rate' is the fraction of detected intervals matching a catalogued ICME/SIR/Sheath within ±12 h (one-to-one). Unmatched intervals are unknown, not verified false positives.")

        with tab2:
            if len(jacc_df) > 0:
                j_mat = jacc_df.set_index(jacc_df.columns[0])
                fig_j = go.Figure(
                    data=go.Heatmap(
                        z=j_mat.values,
                        x=[DETECTOR_LABELS.get(c, c) for c in j_mat.columns],
                        y=[DETECTOR_LABELS.get(r, r) for r in j_mat.index],
                        colorscale="YlGnBu",
                        zmin=0, zmax=1,
                        text=np.round(j_mat.values, 2),
                        texttemplate="%{text}",
                    )
                )
                fig_j.update_layout(title="Pairwise Point-Level Jaccard Similarity (2009–2020)", height=480)
                st.plotly_chart(fig_j, width="stretch")

        with tab3:
            if len(sens_df) > 0:
                sub_rate = sens_df[sens_df["experiment"] == "alert_rate_sweep"]
                fig_s = go.Figure()
                for det, grp in sub_rate.groupby("detector"):
                    grp = grp.sort_values("flagged_pct")
                    fig_s.add_trace(
                        go.Scatter(
                            x=grp["flagged_pct"],
                            y=grp["all_cat_recall"] * 100,
                            mode="lines+markers",
                            name=DETECTOR_LABELS.get(det, det),
                        )
                    )
                fig_s.update_layout(
                    title="Validation Combined Catalogue Recall Across Alert Budgets (2%–10%)",
                    xaxis_title="Flagged Hours (% of Valid Validation Hours)",
                    yaxis_title="Combined Catalogue Recall (%)",
                    height=440,
                )
                st.plotly_chart(fig_s, width="stretch")

        with tab4:
            st.subheader("Isolation Forest Feature Ablation (Validation 2017–2018)")
            st.dataframe(
                ab_df[["ablation", "n_features", "n_intervals", "rc_icme_recall", "sir_recall", "all_cat_recall", "all_cat_match_rate"]],
                width="stretch",
                hide_index=True,
            )

        with tab5:
            if len(cc_df) > 0:
                fig_cc = go.Figure()
                for det, grp in cc_df.groupby("detector"):
                    fig_cc.add_trace(
                        go.Scatter(
                            x=grp["fold"], y=grp["all_cat_recall"] * 100,
                            mode="lines+markers", name=DETECTOR_LABELS.get(det, det),
                        )
                    )
                fig_cc.update_layout(
                    title="Blocked Leave-Two-Years-Out Generalization Across Solar Cycle 24",
                    xaxis_title="Held-Out 2-Year Block (31-Day Purge Gaps)",
                    yaxis_title="Combined Catalogue Recall (%)",
                    height=430,
                )
                st.plotly_chart(fig_cc, width="stretch")

    # ------------------------------------------------------------------
    # VIEW 6: DATA QUALITY & PROVENANCE
    # ------------------------------------------------------------------
    elif page == "Data Quality & Provenance":
        st.title("Data Quality Audit & Source Provenance")
        if qa_report:
            st.subheader("Completeness & Cross-Checks (2009–2020 UTC)")
            c1, c2, c3 = st.columns(3)
            sw = qa_report.get("study_window", {})
            c1.metric("Expected / Actual Rows", f"{sw.get('actual_rows', 0):,}", f"Duplicates: {sw.get('omni_duplicate_timestamps_dropped', 0)}")
            dst_cc = qa_report.get("dst_wdc_vs_omni_crosscheck", {})
            c2.metric("WDC Final vs OMNI Dst Match", f"{dst_cc.get('exact_match_fraction', 0)*100:.2f}%", "Max diff: 0.0 nT")
            b_cc = qa_report.get("b_magnitude_vector_crosscheck", {})
            c3.metric("|B| ≥ |<B>| Check", f"{b_cc.get('fraction_b_mag_ge_vec', 0)*100:.2f}%", f"r = {b_cc.get('correlation_b_mag_vs_vec', 0):.4f}")

            miss_tbl = pd.DataFrame.from_dict(qa_report.get("parameter_missingness", {}), orient="index").reset_index().rename(columns={"index": "Parameter"})
            st.dataframe(miss_tbl, width="stretch", hide_index=True)

        st.subheader("Immutable Raw File Manifest (SHA-256)")
        if manifest:
            rows = []
            for grp_name in ("omni2", "wdc_dst", "catalogues"):
                for rec in manifest.get(grp_name, []):
                    rows.append(
                        {
                            "Group": grp_name,
                            "File": Path(rec["local_path"]).name,
                            "Bytes": rec["bytes"],
                            "SHA-256 (prefix)": rec["sha256"][:16] + "...",
                            "Retrieved (UTC)": rec["retrieved_utc"],
                            "Source URL": rec["url"],
                        }
                    )
            st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

        st.subheader("Reproducibility Commands")
        st.code(
            "pip install -r requirements.txt\n"
            "pip install -e . --no-deps\n"
            "python -m solarwind.acquisition.pipeline\n"
            "python -m solarwind.features.engineer\n"
            "python -m solarwind.features.eda\n"
            "python -m solarwind.detection.pipeline\n"
            "python -m solarwind.interpretation.catalogue\n"
            "pytest -v\n"
            "streamlit run app/streamlit_app.py",
            language="bash",
        )


if __name__ == "__main__":
    main()
