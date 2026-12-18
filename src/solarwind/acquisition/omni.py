"""NASA/SPDF OMNI2 hourly dataset downloader and parser."""

from __future__ import annotations

import hashlib
import json
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from solarwind.config import PROJECT_ROOT, get_paths, load_study_config

# Column definitions verified directly against https://spdf.gsfc.nasa.gov/pub/data/omni/low_res_omni/omni2.text
# Zero-based column indices (word - 1) and documented Fortran fill values.
OMNI2_COLUMNS: list[tuple[int, str, float | int | None]] = [
    (0, "year", None),
    (1, "doy", None),
    (2, "hour", None),
    (3, "bartels_rot", 9999),
    (4, "imf_sc_id", 99),
    (5, "sw_sc_id", 99),
    (6, "n_imf_pts", 999),
    (7, "n_sw_pts", 999),
    (8, "b_mag", 999.9),
    (9, "b_vec_mag", 999.9),
    (12, "b_x_gse_gsm", 999.9),
    (15, "b_y_gsm", 999.9),
    (16, "b_z_gsm", 999.9),
    (17, "sigma_b_mag", 999.9),
    (22, "t_p", 9999999.0),
    (23, "n_p", 999.9),
    (24, "v_sw", 9999.0),
    (27, "na_np_ratio", 9.999),
    (28, "flow_pressure", 99.99),
    (35, "e_field", 999.99),
    (36, "plasma_beta", 999.99),
    (37, "alfven_mach", 999.9),
    (38, "kp_x10", 99),
    (39, "sunspot_r", 999),
    (40, "dst_omni", 99999),
    (41, "ae_omni", 9999),
    (50, "f107", 999.9),
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _portable_path(dest: Path) -> str:
    try:
        return dest.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return dest.as_posix()


def download_with_retry(url: str, dest: Path, retries: int = 3, timeout: int = 45) -> dict[str, Any]:
    """Download URL to dest if not already cached; return provenance metadata."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return {
            "url": url,
            "local_path": _portable_path(dest),
            "bytes": dest.stat().st_size,
            "sha256": sha256_file(dest),
            "status": "cached",
            "retrieved_utc": datetime.fromtimestamp(dest.stat().st_mtime, tz=timezone.utc).isoformat(),
        }

    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "SolarWindResearch/1.0"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = resp.read()
            tmp = dest.with_suffix(dest.suffix + ".tmp")
            tmp.write_bytes(data)
            tmp.replace(dest)
            return {
                "url": url,
                "local_path": _portable_path(dest),
                "bytes": len(data),
                "sha256": sha256_file(dest),
                "status": "downloaded",
                "retrieved_utc": datetime.now(timezone.utc).isoformat(),
            }
        except Exception as exc:
            last_err = exc
            if attempt < retries:
                time.sleep(2 * attempt)
    raise RuntimeError(f"Failed to download {url} after {retries} attempts: {last_err}")


def fetch_omni2_raw(years: list[int] | None = None) -> list[dict[str, Any]]:
    """Download OMNI2 format documentation and yearly ASCII files."""
    cfg = load_study_config()
    paths = get_paths()
    base_url = cfg["sources"]["omni2"]["base_url"]
    doc_url = cfg["sources"]["omni2"]["doc_url"]
    target_years = years or cfg["study_window"]["years"]

    records: list[dict[str, Any]] = []
    doc_dest = paths["raw_omni"] / "omni2.text"
    records.append(download_with_retry(doc_url, doc_dest))

    for yr in target_years:
        fname = cfg["sources"]["omni2"]["file_pattern"].format(year=yr)
        url = f"{base_url}/{fname}"
        dest = paths["raw_omni"] / fname
        records.append(download_with_retry(url, dest))

    return records


def parse_omni2_files(years: list[int] | None = None) -> tuple[pd.DataFrame, dict[str, int]]:
    """Parse cached OMNI2 yearly ASCII files into a canonical UTC DataFrame.

    Returns (dataframe, sentinel_counts_per_column).
    """
    cfg = load_study_config()
    paths = get_paths()
    target_years = years or cfg["study_window"]["years"]

    usecols = [c[0] for c in OMNI2_COLUMNS]
    names = [c[1] for c in OMNI2_COLUMNS]

    frames: list[pd.DataFrame] = []
    for yr in target_years:
        fpath = paths["raw_omni"] / cfg["sources"]["omni2"]["file_pattern"].format(year=yr)
        if not fpath.exists():
            raise FileNotFoundError(f"Missing OMNI2 raw file: {fpath}")
        df_yr = pd.read_csv(
            fpath,
            sep=r"\s+",
            header=None,
            usecols=usecols,
            names=names,
            engine="c",
        )
        frames.append(df_yr)

    df = pd.concat(frames, ignore_index=True)

    # Construct monotonic UTC timestamp from Year, Day-of-Year (1-based), Hour (0..23)
    ts = (
        pd.to_datetime(df["year"].astype(int).astype(str), format="%Y", utc=True)
        + pd.to_timedelta(df["doy"].astype(int) - 1, unit="D")
        + pd.to_timedelta(df["hour"].astype(int), unit="h")
    )
    df.insert(0, "timestamp_utc", ts)

    # Translate documented Fortran fill values to NaN, recording exact sentinel counts
    sentinel_counts: dict[str, int] = {}
    for _, col, fill_val in OMNI2_COLUMNS:
        if fill_val is None:
            continue
        series = df[col].astype(float)
        # Match exact fill value (with tight float tolerance) or >= fill_val for integer-like 9-fills
        if isinstance(fill_val, float):
            is_fill = np.isclose(series, fill_val, rtol=0.0, atol=1e-4)
        else:
            is_fill = series == float(fill_val)
        sentinel_counts[col] = int(is_fill.sum())
        df[col] = series.mask(is_fill, np.nan)

    df = df.sort_values("timestamp_utc").reset_index(drop=True)
    return df, sentinel_counts
