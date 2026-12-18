"""Core unit and regression tests for the solar-wind anomaly detection pipeline."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from solarwind.acquisition.dst import parse_wdc_dst
from solarwind.acquisition.omni import OMNI2_COLUMNS, parse_omni2_files
from solarwind.evaluation.metrics import match_intervals_to_catalogue
from solarwind.features.engineer import build_features
from solarwind.intervals.merge import flags_to_intervals


def test_omni2_sentinel_masking_and_extreme_preservation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify OMNI2 Fortran 9-fill codes convert strictly to NaN while extreme valid values remain intact."""
    # Build a synthetic 2-row OMNI2 55-column space-delimited file:
    # Row 0: extreme physically valid values (V_sw=1250, N_p=85.5, T_p=1.2e6, |B|=42.5, B_z=-38.2)
    # Row 1: documented Fortran fill values for all core parameters
    row_valid = ["0"] * 55
    row_valid[0], row_valid[1], row_valid[2] = "2015", "76", "5"
    row_valid[8] = "42.5"       # b_mag
    row_valid[9] = "41.8"       # b_vec_mag
    row_valid[12] = "10.0"      # b_x
    row_valid[15] = "12.0"      # b_y_gsm
    row_valid[16] = "-38.2"     # b_z_gsm
    row_valid[22] = "1200000."  # t_p
    row_valid[23] = "85.5"      # n_p
    row_valid[24] = "1250."     # v_sw
    row_valid[40] = "-223"      # dst_omni

    row_fill = ["0"] * 55
    row_fill[0], row_fill[1], row_fill[2] = "2015", "76", "6"
    for idx, _, fill_val in OMNI2_COLUMNS:
        if fill_val is not None:
            row_fill[idx] = str(fill_val)

    raw_omni_dir = tmp_path / "omni"
    raw_omni_dir.mkdir()
    (raw_omni_dir / "omni2_2015.dat").write_text(
        " ".join(row_valid) + "\n" + " ".join(row_fill) + "\n", encoding="utf-8"
    )

    monkeypatch.setattr(
        "solarwind.acquisition.omni.get_paths",
        lambda: {"raw_omni": raw_omni_dir},
    )

    df, sentinels = parse_omni2_files(years=[2015])
    assert len(df) == 2

    # Row 0: extreme valid values preserved exactly
    assert df.loc[0, "v_sw"] == pytest.approx(1250.0)
    assert df.loc[0, "n_p"] == pytest.approx(85.5)
    assert df.loc[0, "t_p"] == pytest.approx(1200000.0)
    assert df.loc[0, "b_mag"] == pytest.approx(42.5)
    assert df.loc[0, "b_z_gsm"] == pytest.approx(-38.2)

    # Row 1: documented fill values converted strictly to NaN
    for col in ("v_sw", "n_p", "t_p", "b_mag", "b_z_gsm", "dst_omni"):
        assert pd.isna(df.loc[1, col]), f"Expected NaN for fill value in {col}"
        assert sentinels[col] == 1


def test_wdc_kyoto_hapi_timestamp_flooring_and_fill(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify WDC Kyoto HAPI bin-center HH:29:30Z timestamps floor accurately to HH:00:00Z UTC."""
    raw_dst_dir = tmp_path / "dst"
    raw_dst_dir.mkdir()
    csv_content = (
        "# HAPI header comment\n"
        "2017-09-08T00:29:30Z,-122,20\n"
        "2017-09-08T01:29:30Z,99999,20\n"
    )
    (raw_dst_dir / "wdc_dst_final_2009_2020.csv").write_text(csv_content, encoding="utf-8")

    monkeypatch.setattr(
        "solarwind.acquisition.dst.get_paths",
        lambda: {"raw_dst": raw_dst_dir},
    )

    df, sentinels = parse_wdc_dst()
    assert len(df) == 2
    assert df.loc[0, "timestamp_utc"] == pd.Timestamp("2017-09-08T00:00:00Z")
    assert df.loc[1, "timestamp_utc"] == pd.Timestamp("2017-09-08T01:00:00Z")
    assert df.loc[0, "dst_nt"] == pytest.approx(-122.0)
    assert pd.isna(df.loc[1, "dst_nt"])
    assert sentinels["dst_nt"] == 1


def test_build_features_strict_causality() -> None:
    """Perturbing future rows (t > 700) must leave all engineered features at t <= 700 bit-identical."""
    rng = np.random.default_rng(123)
    n = 800
    ts = pd.date_range("2015-01-01T00:00:00Z", periods=n, freq="1h", tz="UTC")
    base = pd.DataFrame(
        {
            "timestamp_utc": ts,
            "v_sw": rng.normal(420.0, 60.0, size=n).clip(250.0, 900.0),
            "n_p": rng.lognormal(1.5, 0.5, size=n).clip(0.5, 80.0),
            "t_p": rng.lognormal(11.0, 0.6, size=n).clip(5e3, 2e6),
            "b_mag": rng.lognormal(1.6, 0.4, size=n).clip(0.5, 50.0),
            "b_z_gsm": rng.normal(0.0, 2.5, size=n),
            "core5_complete": True,
            "split": ["train"] * 600 + ["test"] * 200,
        }
    )

    perturbed = base.copy()
    perturbed.loc[701:, "v_sw"] = 1800.0
    perturbed.loc[701:, "n_p"] = 120.0
    perturbed.loc[701:, "t_p"] = 5.0e6
    perturbed.loc[701:, "b_mag"] = 60.0
    perturbed.loc[701:, "b_z_gsm"] = -45.0

    f_base = build_features(base)
    f_pert = build_features(perturbed)

    pd.testing.assert_frame_equal(
        f_base.iloc[:701].reset_index(drop=True),
        f_pert.iloc[:701].reset_index(drop=True),
        check_exact=True,
    )


def test_flags_to_intervals_bridging_duration_and_empty() -> None:
    """Verify gap bridging, minimum bridged-span filtering, and empty-flag handling."""
    ts = pd.date_range("2018-01-01T00:00:00Z", periods=30, freq="1h", tz="UTC")
    df = pd.DataFrame(
        {
            "timestamp_utc": ts,
            "flag": False,
            "score": np.linspace(0.0, 2.9, 30),
            "split": "validation",
        }
    )

    # Empty flags -> empty DataFrame with expected schema
    empty_iv = flags_to_intervals(df, "flag", "score", min_duration_hours=3, max_gap_bridge_hours=3)
    assert len(empty_iv) == 0

    # Cluster 1: hours 2 and 5 (2-hour gap <= 3 -> bridged span 4h >= 3h -> retained)
    # Cluster 2: hours 12 and 13 (span 2h < 3h -> filtered out)
    # Cluster 3: hours 20, 21, 22, 23 (span 4h >= 3h -> retained, separated from Cluster 2 by 6h gap)
    df.loc[[2, 5, 12, 13, 20, 21, 22, 23], "flag"] = True
    ivs = flags_to_intervals(df, "flag", "score", min_duration_hours=3, max_gap_bridge_hours=3, detector_name="test")

    assert len(ivs) == 2
    assert list(ivs["duration_hours"]) == [4, 4]
    assert list(ivs["flagged_hours"]) == [2, 4]
    assert ivs.loc[0, "start_utc"] == ts[2]
    assert ivs.loc[0, "end_utc"] == ts[5]
    assert ivs.loc[1, "start_utc"] == ts[20]
    assert ivs.loc[1, "end_utc"] == ts[23]


def test_match_intervals_to_catalogue_strict_one_to_one() -> None:
    """Two overlapping detected intervals must not both claim the same single catalogue event."""
    det = pd.DataFrame(
        {
            "start_utc": [
                pd.Timestamp("2017-09-07T00:00:00Z"),
                pd.Timestamp("2017-09-07T14:00:00Z"),
            ],
            "end_utc": [
                pd.Timestamp("2017-09-07T10:00:00Z"),
                pd.Timestamp("2017-09-07T22:00:00Z"),
            ],
        }
    )
    cat = pd.DataFrame(
        {
            "catalog_id": ["RC_ICME_0001"],
            "source": ["Richardson_Cane"],
            "event_type": ["ICME"],
            "start_utc": [pd.Timestamp("2017-09-07T02:00:00Z")],
            "end_utc": [pd.Timestamp("2017-09-07T20:00:00Z")],
        }
    )

    summary, match_df = match_intervals_to_catalogue(det, cat, tolerance_hours=12.0, period_years=1.0)
    assert summary["n_detected"] == 2
    assert summary["n_catalogue"] == 1
    assert summary["n_matched"] == 1
    assert summary["event_recall"] == pytest.approx(1.0)
    assert summary["catalogue_match_rate"] == pytest.approx(0.5)
    assert len(match_df) == 1
