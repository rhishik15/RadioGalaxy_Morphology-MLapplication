from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import DEFAULT_CONFIG_PATH, load_config, project_path
from src.logging_utils import configure_logging
from src.validation.common import allowed_family_labels, validate_image_file


LOGGER = logging.getLogger(__name__)

ARTIFACTS = {
    "rare_label_store": "data/interim/rare_label_store.parquet",
    "dr3_candidates": "data/interim/dr3_candidates.parquet",
    "matched_rare_labels": "data/interim/matched_rare_labels.parquet",
    "background_candidates": "data/interim/background_candidates.parquet",
    "rare_training_manifest": "data/processed/rare_training_manifest.parquet",
}
REQUIRED_REPORTS = [
    "reports/catalog/feature_quality_summary.csv",
    "reports/matching/match_summary.csv",
    "reports/metrics/background_sampling_summary.csv",
    "reports/cutouts/render_manifest.csv",
    "reports/cutouts/training_manifest_quality_summary.csv",
]


def smoke_check(config: dict[str, Any], sample_size: int) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    frames: dict[str, pd.DataFrame] = {}
    for name, relative_path in ARTIFACTS.items():
        path = project_path(relative_path)
        if not path.exists():
            rows.append(_row(name, "exists", False, f"missing file: {path}"))
            continue
        frame = pd.read_parquet(path)
        frames[name] = frame
        rows.append(_row(name, "exists", True, f"{len(frame)} rows"))
        rows.extend(_check_required_columns(name, frame))
        rows.extend(_check_coordinates(name, frame))
        rows.extend(_check_labels(name, frame, allowed_family_labels(config)))
    if "rare_training_manifest" in frames:
        rows.extend(_check_training_manifest(frames["rare_training_manifest"], config, sample_size))
    for report in REQUIRED_REPORTS:
        path = project_path(report)
        rows.append(_row("reports", report, path.exists(), str(path)))
    result = pd.DataFrame(rows)
    failed = result.loc[~result["ok"]]
    if not failed.empty:
        raise ValueError("Smoke check failed:\n" + failed.to_string(index=False))
    return result


def _check_required_columns(name: str, frame: pd.DataFrame) -> list[dict[str, object]]:
    required_by_name = {
        "rare_label_store": {"source_name", "ra_deg", "dec_deg", "family_label"},
        "dr3_candidates": {"Source_Name", "RA", "DEC", "snr", "flux_ratio", "major_axis", "axis_ratio"},
        "matched_rare_labels": {"source_name", "ra_deg", "dec_deg", "family_label", "match_sep_arcsec"},
        "background_candidates": {"Source_Name", "RA", "DEC", "family_label"},
        "rare_training_manifest": {"source_id", "family_label", "fits_path", "png_path"},
    }
    required = required_by_name.get(name, set())
    missing = sorted(required.difference(frame.columns))
    return [_row(name, "required_columns", not missing, f"missing={missing}")]


def _check_coordinates(name: str, frame: pd.DataFrame) -> list[dict[str, object]]:
    if {"ra_deg", "dec_deg"}.issubset(frame.columns):
        ra_column, dec_column = "ra_deg", "dec_deg"
    elif {"RA", "DEC"}.issubset(frame.columns):
        ra_column, dec_column = "RA", "DEC"
    else:
        return []
    ra = pd.to_numeric(frame[ra_column], errors="coerce")
    dec = pd.to_numeric(frame[dec_column], errors="coerce")
    valid = np.isfinite(ra) & np.isfinite(dec) & (ra >= 0.0) & (ra < 360.0) & (dec >= -90.0) & (dec <= 90.0)
    return [_row(name, "valid_coordinates", bool(valid.all()), f"invalid={int((~valid).sum())}")]


def _check_labels(name: str, frame: pd.DataFrame, allowed: list[str]) -> list[dict[str, object]]:
    if "family_label" not in frame.columns:
        return []
    invalid = ~frame["family_label"].isin(set(allowed))
    return [_row(name, "allowed_family_labels", bool(~invalid.any()), f"invalid={sorted(frame.loc[invalid, 'family_label'].dropna().unique())}")]


def _check_training_manifest(frame: pd.DataFrame, config: dict[str, Any], sample_size: int) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    rows.append(_row("rare_training_manifest", "unique_source_id", not frame["source_id"].duplicated().any(), ""))
    class_counts = frame["family_label"].value_counts()
    rows.append(_row("rare_training_manifest", "non_empty_classes", bool((class_counts > 0).all()), class_counts.to_dict()))
    expected_size = int(config["cutouts"]["image_size_model"])
    sample = frame.head(sample_size)
    invalid_pngs = []
    for row in sample.itertuples(index=False):
        valid, error, _ = validate_image_file(Path(row.png_path), expected_size)
        if not valid:
            invalid_pngs.append({"source_id": row.source_id, "error": error})
    rows.append(_row("rare_training_manifest", "sample_pngs_valid", not invalid_pngs, invalid_pngs))
    return rows


def _row(scope: str, check: str, ok: bool, detail: object) -> dict[str, object]:
    return {"scope": scope, "check": check, "ok": bool(ok), "detail": detail}


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Smoke-check rare radio morphology pipeline artifacts.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--sample-size", type=int, default=50)
    parser.add_argument("--log-level", default="INFO")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    configure_logging(args.log_level)
    config = load_config(args.config)
    result = smoke_check(config, args.sample_size)
    print(result.to_string(index=False))


if __name__ == "__main__":
    main()
