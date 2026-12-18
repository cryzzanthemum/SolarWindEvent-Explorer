"""End-to-end acquisition, provenance manifest, and quality-audit runner."""

from __future__ import annotations

import json
from datetime import datetime, timezone

from solarwind.acquisition.catalogues import fetch_catalogues_raw, parse_all_catalogues
from solarwind.acquisition.dst import fetch_wdc_dst_raw, parse_wdc_dst
from solarwind.acquisition.omni import fetch_omni2_raw, parse_omni2_files
from solarwind.config import get_paths
from solarwind.quality.audit import audit_and_merge, plot_coverage_missingness


def run_acquisition_pipeline() -> None:
    paths = get_paths()

    print("[acquisition] Fetching NASA/SPDF OMNI2 hourly files (2009-2020)...")
    omni_manifest = fetch_omni2_raw()
    print(f"              Retrieved/cached {len(omni_manifest)} OMNI2 files.")

    print("[acquisition] Fetching WDC Kyoto Final Dst (HAPI hour_dst_final, 2009-2020)...")
    dst_manifest = fetch_wdc_dst_raw()
    print(f"              Retrieved/cached {len(dst_manifest)} WDC Dst files.")

    print("[acquisition] Fetching Richardson & Cane ICME and Nguyen et al. (2025) SIR/ICME/Sheath catalogues...")
    cat_manifest = fetch_catalogues_raw()
    print(f"              Retrieved/cached {len(cat_manifest)} catalogue files.")

    # Save immutable raw manifest with SHA-256 checksums
    manifest = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "omni2": omni_manifest,
        "wdc_dst": dst_manifest,
        "catalogues": cat_manifest,
    }
    manifest_path = paths["raw"] / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print("[acquisition] Parsing OMNI2 and WDC Kyoto Final Dst...")
    omni_df, omni_sentinels = parse_omni2_files()
    dst_df, dst_sentinels = parse_wdc_dst()

    print("[acquisition] Running schema, sentinel, coordinate, and cross-source quality audit...")
    merged_df, report = audit_and_merge(omni_df, dst_df, omni_sentinels, dst_sentinels)

    processed_path = paths["processed"] / "solar_wind_hourly.parquet"
    merged_df.to_parquet(processed_path, index=False)

    # Save a compact sample month (September 2017 geomagnetic storm)
    sample_df = merged_df[
        (merged_df["timestamp_utc"] >= "2017-09-01T00:00:00Z")
        & (merged_df["timestamp_utc"] <= "2017-09-30T23:00:00Z")
    ]
    sample_df.to_csv(paths["sample"] / "sample_2017_sep.csv", index=False)

    print("[acquisition] Parsing reference catalogues (2009-2020)...")
    cat_df = parse_all_catalogues()
    cat_df.to_parquet(paths["processed"] / "reference_catalogues.parquet", index=False)
    cat_df.to_csv(paths["processed"] / "reference_catalogues.csv", index=False)

    report["catalogue_counts_2009_2020"] = {
        f"{src}:{etype}": int(cnt)
        for (src, etype), cnt in cat_df.groupby(["source", "event_type"]).size().items()
    }
    report_path = paths["outputs"] / "data_quality_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    fig_path = paths["figures"] / "fig01_data_coverage_missingness.png"
    plot_coverage_missingness(merged_df, fig_path)

    print("[acquisition] Complete.")
    print(f"              Rows: {len(merged_df):,} | Core-5 complete: {report['core5_complete_pct']:.2f}%")
    print(f"              WDC Final Dst vs OMNI Dst exact match: {report['dst_wdc_vs_omni_crosscheck']['exact_match_fraction']*100:.2f}%")
    print(f"              Catalogues in 2009-2020: {report['catalogue_counts_2009_2020']}")


if __name__ == "__main__":
    run_acquisition_pipeline()
