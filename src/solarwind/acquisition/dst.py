"""WDC Kyoto Final Dst index downloader and parser via HAPI v3.3.1."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from solarwind.acquisition.omni import download_with_retry
from solarwind.config import get_paths, load_study_config


def fetch_wdc_dst_raw() -> list[dict[str, Any]]:
    """Download WDC Kyoto Final Dst metadata and hourly CSV for the study window."""
    cfg = load_study_config()
    paths = get_paths()
    hapi_base = cfg["sources"]["wdc_dst"]["hapi_base_url"]
    dataset_id = cfg["sources"]["wdc_dst"]["dataset_id"]

    # Extend time.max by 1 hour so the 2020-12-31T23:29:30Z bin center is included
    t_min = cfg["study_window"]["start_utc"]
    t_max = "2021-01-01T00:00:00Z"

    info_url = f"{hapi_base}/info?id={dataset_id}"
    data_url = (
        f"{hapi_base}/data?id={dataset_id}"
        f"&time.min={t_min}&time.max={t_max}&format=csv&include=header"
    )

    records = [
        download_with_retry(info_url, paths["raw_dst"] / "wdc_dst_final_info.json"),
        download_with_retry(data_url, paths["raw_dst"] / "wdc_dst_final_2009_2020.csv"),
    ]
    return records


def parse_wdc_dst() -> tuple[pd.DataFrame, dict[str, int]]:
    """Parse cached WDC Kyoto Final Dst CSV, aligning bin centers to hour start UTC."""
    cfg = load_study_config()
    paths = get_paths()
    fpath = paths["raw_dst"] / "wdc_dst_final_2009_2020.csv"
    if not fpath.exists():
        raise FileNotFoundError(f"Missing WDC Kyoto Dst file: {fpath}")

    df = pd.read_csv(fpath, comment="#", header=None, names=["time_center_utc", "dst_nt", "dst_version_code"])
    ts_center = pd.to_datetime(df["time_center_utc"], utc=True)
    # WDC Kyoto HAPI timestamps are bin centers (HH:29:30Z); floor to HH:00:00Z to match OMNI2 bin start
    df["timestamp_utc"] = ts_center.dt.floor("h")

    fill_val = float(cfg["sources"]["wdc_dst"]["fill_value"])
    dst_vals = pd.to_numeric(df["dst_nt"], errors="coerce")
    is_fill = np.isclose(dst_vals, fill_val, rtol=0.0, atol=1e-4)
    sentinel_counts = {"dst_nt": int(is_fill.sum())}
    df["dst_nt"] = dst_vals.mask(is_fill, np.nan)
    df["dst_version_code"] = pd.to_numeric(df["dst_version_code"], errors="coerce")

    out = (
        df[["timestamp_utc", "dst_nt", "dst_version_code"]]
        .sort_values("timestamp_utc")
        .reset_index(drop=True)
    )
    return out, sentinel_counts
