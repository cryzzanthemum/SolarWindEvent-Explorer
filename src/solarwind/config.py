"""Configuration loading and path resolution utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def load_study_config() -> dict[str, Any]:
    return load_yaml(PROJECT_ROOT / "configs" / "study.yaml")


def load_detectors_config() -> dict[str, Any]:
    return load_yaml(PROJECT_ROOT / "configs" / "detectors.yaml")


def get_paths() -> dict[str, Path]:
    return {
        "root": PROJECT_ROOT,
        "configs": PROJECT_ROOT / "configs",
        "raw": PROJECT_ROOT / "data" / "raw",
        "raw_omni": PROJECT_ROOT / "data" / "raw" / "omni",
        "raw_dst": PROJECT_ROOT / "data" / "raw" / "dst",
        "raw_catalogues": PROJECT_ROOT / "data" / "raw" / "catalogues",
        "processed": PROJECT_ROOT / "data" / "processed",
        "sample": PROJECT_ROOT / "data" / "sample",
        "outputs": PROJECT_ROOT / "outputs",
        "figures": PROJECT_ROOT / "reports" / "figures",
        "tables": PROJECT_ROOT / "reports" / "tables",
        "reports": PROJECT_ROOT / "reports",
    }
