from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from astropy.coordinates import SkyCoord
import astropy.units as u
from PIL import Image, ImageDraw

from src.config import DEFAULT_CONFIG_PATH, load_config, project_path
from src.logging_utils import configure_logging
from src.validation.common import validate_coordinates


LOGGER = logging.getLogger(__name__)


def _dr3_prefixed(candidates: pd.DataFrame) -> pd.DataFrame:
    return candidates.rename(columns={column: f"dr3_{column}" for column in candidates.columns})


def _build_summary(
    labels: pd.DataFrame,
    matched: pd.DataFrame,
    unmatched: pd.DataFrame,
    radius_arcsec: float,
) -> pd.DataFrame:
    total_by_family = labels.groupby("family_label").size().rename("rare_label_count")
    matched_by_family = matched.groupby("family_label").size().rename("matched_count")
    unmatched_by_family = unmatched.groupby("family_label").size().rename("unmatched_count")
    summary = pd.concat([total_by_family, matched_by_family, unmatched_by_family], axis=1).fillna(0)
    summary = summary.astype(
        {
            "rare_label_count": int,
            "matched_count": int,
            "unmatched_count": int,
        }
    )
    summary["match_fraction"] = summary["matched_count"] / summary["rare_label_count"]
    summary["radius_arcsec"] = radius_arcsec
    return summary.reset_index()


def _write_histogram(matches: pd.DataFrame, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    width = 900
    height = 560
    margin_left = 70
    margin_right = 30
    margin_top = 35
    margin_bottom = 70
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    plot_left = margin_left
    plot_right = width - margin_right
    plot_top = margin_top
    plot_bottom = height - margin_bottom
    draw.line((plot_left, plot_bottom, plot_right, plot_bottom), fill="black", width=2)
    draw.line((plot_left, plot_top, plot_left, plot_bottom), fill="black", width=2)
    if not matches.empty:
        values = matches["match_sep_arcsec"].dropna().to_numpy()
        counts, _ = np.histogram(values, bins=30)
        max_count = max(int(counts.max()), 1)
        bar_width = (plot_right - plot_left) / len(counts)
        for index, count in enumerate(counts):
            x0 = plot_left + index * bar_width
            x1 = plot_left + (index + 1) * bar_width - 1
            y0 = plot_bottom - (count / max_count) * (plot_bottom - plot_top)
            draw.rectangle((x0, y0, x1, plot_bottom), fill="#3366aa")
    image.save(output_path)


def match_rare_to_dr3(config: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    labels_path = project_path(config["labels"]["rare_label_store"])
    candidates_path = project_path(config["catalog"]["dr3_candidates"])
    labels = pd.read_parquet(labels_path)
    candidates = pd.read_parquet(candidates_path)
    if labels.empty:
        raise ValueError(f"Rare label store is empty: {labels_path}")
    if candidates.empty:
        raise ValueError(f"DR3 candidate table is empty: {candidates_path}")
    required_label_cols = {"ra_deg", "dec_deg", "family_label"}
    required_candidate_cols = {"RA", "DEC", "Source_Name"}
    missing_label_cols = required_label_cols.difference(labels.columns)
    missing_candidate_cols = required_candidate_cols.difference(candidates.columns)
    if missing_label_cols:
        raise ValueError(f"Rare labels missing required columns: {sorted(missing_label_cols)}")
    if missing_candidate_cols:
        raise ValueError(f"DR3 candidates missing required columns: {sorted(missing_candidate_cols)}")
    raw_label_count = len(labels)
    raw_candidate_count = len(candidates)
    labels = validate_coordinates(
        labels,
        "ra_deg",
        "dec_deg",
        project_path("reports/matching/invalid_coordinates_rare_labels.csv"),
        "invalid rare label coordinates",
    )
    candidates = validate_coordinates(
        candidates,
        "RA",
        "DEC",
        project_path("reports/matching/invalid_coordinates_dr3_candidates.csv"),
        "invalid DR3 candidate coordinates",
    )
    LOGGER.info("Rare label coordinates valid: %d/%d", len(labels), raw_label_count)
    LOGGER.info("DR3 candidate coordinates valid: %d/%d", len(candidates), raw_candidate_count)
    if labels.empty:
        raise ValueError("No rare label rows have valid finite coordinates")
    if candidates.empty:
        raise ValueError("No DR3 candidate rows have valid finite coordinates")
    radius_arcsec = float(config["matching"].get("radius_arcsec", 5.0))
    label_coords = SkyCoord(labels["ra_deg"].to_numpy() * u.deg, labels["dec_deg"].to_numpy() * u.deg)
    candidate_coords = SkyCoord(candidates["RA"].to_numpy() * u.deg, candidates["DEC"].to_numpy() * u.deg)
    nearest_index, separation, _ = label_coords.match_to_catalog_sky(candidate_coords)
    labels_with_match = labels.copy()
    labels_with_match["_nearest_dr3_index"] = nearest_index
    labels_with_match["match_sep_arcsec"] = separation.arcsec
    matched_mask = labels_with_match["match_sep_arcsec"] <= radius_arcsec
    matched_labels = labels_with_match.loc[matched_mask].reset_index(drop=True)
    unmatched = labels_with_match.loc[~matched_mask].drop(columns=["_nearest_dr3_index"]).reset_index(drop=True)
    matched_candidates = candidates.iloc[matched_labels["_nearest_dr3_index"].to_numpy()].reset_index(drop=True)
    matched = pd.concat(
        [
            matched_labels.drop(columns=["_nearest_dr3_index"]),
            _dr3_prefixed(matched_candidates),
        ],
        axis=1,
    )
    matched["duplicate_dr3_match"] = matched.duplicated("dr3_Source_Name", keep=False)
    summary = _build_summary(labels, matched, unmatched, radius_arcsec)
    for row in summary.itertuples(index=False):
        LOGGER.info(
            "family_label=%s matched=%d unmatched=%d total=%d",
            row.family_label,
            row.matched_count,
            row.unmatched_count,
            row.rare_label_count,
        )
    return matched, unmatched, summary


def write_outputs(
    matched: pd.DataFrame,
    unmatched: pd.DataFrame,
    summary: pd.DataFrame,
    config: dict[str, Any],
) -> None:
    matched_path = project_path(config["matching"]["matched_rare_labels"])
    unmatched_path = project_path(config["matching"]["unmatched_rare_labels"])
    summary_path = project_path(config["matching"]["match_summary"])
    histogram_path = project_path(config["matching"]["match_distance_histogram"])
    matched_path.parent.mkdir(parents=True, exist_ok=True)
    unmatched_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    matched.to_parquet(matched_path, index=False)
    unmatched.to_csv(unmatched_path, index=False)
    summary.to_csv(summary_path, index=False)
    _write_histogram(matched, histogram_path)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Match rare label positions to nearest LoTSS DR3 candidates.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--log-level", default="INFO")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    configure_logging(args.log_level)
    config = load_config(args.config)
    matched, unmatched, summary = match_rare_to_dr3(config)
    write_outputs(matched, unmatched, summary, config)
    print(f"Matched {len(matched)} rare labels; {len(unmatched)} unmatched.")


if __name__ == "__main__":
    main()
