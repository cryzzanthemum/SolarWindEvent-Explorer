"""Reference event catalogue downloaders and parsers.

Covers:
1. Richardson & Cane Near-Earth ICME list (HTML table, ACE Science Center / Caltech).
2. Nguyen, Bernoux & Ferlin (2025) OMNI SIR, ICME, and Sheath catalogues (doi:10.57745/BYC2WC).
"""

from __future__ import annotations

import re
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

import pandas as pd

from solarwind.acquisition.omni import download_with_retry
from solarwind.config import get_paths, load_study_config


class _SimpleTableParser(HTMLParser):
    """Minimal stdlib HTML table parser for Richardson & Cane icmetable2.htm."""

    def __init__(self) -> None:
        super().__init__()
        self.in_td = False
        self.in_tr = False
        self.current_cell: list[str] = []
        self.current_row: list[str] = []
        self.rows: list[list[str]] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        if t == "tr":
            self.in_tr = True
            self.current_row = []
        elif t in ("td", "th") and self.in_tr:
            self.in_td = True
            self.current_cell = []

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in ("td", "th") and self.in_td:
            self.in_td = False
            text = re.sub(r"\s+", " ", "".join(self.current_cell)).strip()
            self.current_row.append(text)
        elif t == "tr" and self.in_tr:
            self.in_tr = False
            if self.current_row:
                self.rows.append(self.current_row)

    def handle_data(self, data: str) -> None:
        if self.in_td:
            self.current_cell.append(data)


def fetch_catalogues_raw() -> list[dict[str, Any]]:
    """Download Richardson & Cane ICME table and Nguyen et al. (2025) SIR/ICME/Sheath tables."""
    cfg = load_study_config()
    paths = get_paths()

    records: list[dict[str, Any]] = []
    rc_url = cfg["sources"]["richardson_cane_icme"]["url"]
    records.append(download_with_retry(rc_url, paths["raw_catalogues"] / "richardson_cane_icme.htm"))

    dv_base = cfg["sources"]["nguyen_catalogues"]["dataverse_api"]
    for name, file_id in cfg["sources"]["nguyen_catalogues"]["files"].items():
        url = f"{dv_base}/{file_id}"
        dest = paths["raw_catalogues"] / f"nguyen_{name}_omni.tab"
        records.append(download_with_retry(url, dest))

    return records


_RC_DT_RE = re.compile(r"(\d{4})/(\d{2})/(\d{2})\s+(\d{2})(\d{2})")


def _parse_rc_timestamp(text: str) -> pd.Timestamp:
    """Parse Richardson & Cane timestamp like '2015/03/17 0445' or '2015/03/17 0445 (S)'."""
    m = _RC_DT_RE.search(text or "")
    if not m:
        return pd.NaT
    yr, mo, dy, hh, mm = m.groups()
    if int(hh) == 24:
        base = pd.Timestamp(f"{yr}-{mo}-{dy} 00:00:00", tz="UTC") + pd.Timedelta(days=1)
        return base + pd.Timedelta(minutes=int(mm))
    try:
        return pd.Timestamp(f"{yr}-{mo}-{dy} {hh}:{mm}:00", tz="UTC")
    except ValueError:
        return pd.NaT


def parse_richardson_cane(start_utc: pd.Timestamp, end_utc: pd.Timestamp) -> pd.DataFrame:
    """Parse Richardson & Cane HTML table into standardized ICME records."""
    paths = get_paths()
    fpath = paths["raw_catalogues"] / "richardson_cane_icme.htm"
    html = fpath.read_text(encoding="utf-8", errors="replace")

    parser = _SimpleTableParser()
    parser.feed(html)

    records: list[dict[str, Any]] = []
    idx = 0
    for row in parser.rows:
        if len(row) < 4:
            continue
        dist_ts = _parse_rc_timestamp(row[0])
        if pd.isna(dist_ts):
            continue
        icme_start = _parse_rc_timestamp(row[1])
        icme_end = _parse_rc_timestamp(row[2])
        # Use disturbance onset as overall event start (includes sheath), fallback to icme_start
        ev_start = dist_ts if not pd.isna(dist_ts) else icme_start
        ev_end = icme_end if not pd.isna(icme_end) else ev_start + pd.Timedelta(hours=24)
        if pd.isna(ev_start) or pd.isna(ev_end) or ev_end <= ev_start:
            continue
        if ev_end < start_utc or ev_start > end_utc:
            continue
        idx += 1
        records.append(
            {
                "catalog_id": f"RC_ICME_{idx:04d}",
                "source": "Richardson_Cane",
                "event_type": "ICME",
                "start_utc": ev_start,
                "end_utc": ev_end,
                "icme_ejecta_start_utc": icme_start,
                "duration_hours": (ev_end - ev_start).total_seconds() / 3600.0,
                "origin_tag": "RC_table",
                "notes": f"disturbance={row[0]}; ejecta={row[1]}..{row[2]}",
            }
        )

    return pd.DataFrame(records)


def _parse_nguyen_tab(fpath: Path, event_type: str, prefix: str, start_utc: pd.Timestamp, end_utc: pd.Timestamp) -> pd.DataFrame:
    """Parse semicolon-delimited Nguyen et al. (2025) Dataverse .tab file."""
    lines = fpath.read_text(encoding="utf-8", errors="replace").splitlines()
    records: list[dict[str, Any]] = []
    idx = 0
    for line in lines[1:]:
        cleaned = line.strip().strip('"')
        parts = cleaned.split(";")
        if len(parts) < 4:
            continue
        _, begin_s, end_s, origin = parts[0], parts[1].strip(), parts[2].strip(), parts[3].strip()
        ts_start = pd.to_datetime(begin_s, dayfirst=True, utc=True, errors="coerce")
        ts_end = pd.to_datetime(end_s, dayfirst=True, utc=True, errors="coerce")
        if pd.isna(ts_start) or pd.isna(ts_end) or ts_end <= ts_start:
            continue
        if ts_end < start_utc or ts_start > end_utc:
            continue
        idx += 1
        records.append(
            {
                "catalog_id": f"{prefix}_{idx:04d}",
                "source": "Nguyen_et_al_2025",
                "event_type": event_type,
                "start_utc": ts_start,
                "end_utc": ts_end,
                "icme_ejecta_start_utc": pd.NaT,
                "duration_hours": (ts_end - ts_start).total_seconds() / 3600.0,
                "origin_tag": origin,
                "notes": f"origin={origin}",
            }
        )
    return pd.DataFrame(records)


def parse_all_catalogues() -> pd.DataFrame:
    """Parse all reference catalogues and filter to the configured study window."""
    cfg = load_study_config()
    paths = get_paths()
    start_utc = pd.Timestamp(cfg["study_window"]["start_utc"])
    end_utc = pd.Timestamp(cfg["study_window"]["end_utc"])

    rc_df = parse_richardson_cane(start_utc, end_utc)
    sir_df = _parse_nguyen_tab(paths["raw_catalogues"] / "nguyen_sir_omni.tab", "SIR", "NG_SIR", start_utc, end_utc)
    icme_df = _parse_nguyen_tab(paths["raw_catalogues"] / "nguyen_icme_omni.tab", "ICME", "NG_ICME", start_utc, end_utc)
    sheath_df = _parse_nguyen_tab(paths["raw_catalogues"] / "nguyen_sheath_omni.tab", "Sheath", "NG_SH", start_utc, end_utc)

    combined = pd.concat([rc_df, sir_df, icme_df, sheath_df], ignore_index=True)
    combined = combined.sort_values(["start_utc", "source", "event_type"]).reset_index(drop=True)
    return combined
