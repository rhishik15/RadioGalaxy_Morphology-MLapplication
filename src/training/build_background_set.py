from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

import pandas as pd
from astropy.coordinates import SkyCoord
import astropy.units as u

from src.config import DEFAULT_CONFIG_PATH, load_config, project_path
from src.logging_utils import configure_logging
from src.validation.common import validate_coordinates


LOGGER = logging.getLogger(__name__)


def _make_quantile_bins(values: pd.Series, bins: int) -> pd.Series:
    ranked = values.rank(method="first")
    try:
        return pd.qcut(ranked, q=bins, labels=False, duplicates="drop")
    except ValueError:
        return pd.Series(0, index=values.index, dtype="int64")


def _candidate_bin_frame(candidates: pd.DataFrame, bins: int) -> pd.DataFrame:
    frame = candidates.copy()
    frame = frame.dropna(subset=["RA", "DEC", "major_axis", "Total_flux"]).reset_index(drop=True)
    frame["major_axis_bin"] = _make_quantile_bins(frame["major_axis"], bins)
    frame["total_flux_bin"] = _make_quantile_bins(frame["Total_flux"], bins)
    frame["sample_bin"] = frame["major_axis_bin"].astype(str) + "_" + frame["total_flux_bin"].astype(str)
    return frame


def _rare_bin_counts(rare: pd.DataFrame, matched: pd.DataFrame, bins: int) -> pd.Series:
    if not matched.empty and {"dr3_major_axis", "dr3_Total_flux"}.issubset(matched.columns):
        rare_features = matched[["dr3_major_axis", "dr3_Total_flux"]].rename(
            columns={"dr3_major_axis": "major_axis", "dr3_Total_flux": "Total_flux"}
        )
    else:
        rare_features = rare[["angular_size_arcsec", "flux_144"]].rename(
            columns={"angular_size_arcsec": "major_axis", "flux_144": "Total_flux"}
        )
    rare_features = rare_features.dropna(subset=["major_axis", "Total_flux"]).reset_index(drop=True)
    if rare_features.empty:
        return pd.Series(dtype="int64")
    rare_features["major_axis_bin"] = _make_quantile_bins(rare_features["major_axis"], bins)
    rare_features["total_flux_bin"] = _make_quantile_bins(rare_features["Total_flux"], bins)
    sample_bins = rare_features["major_axis_bin"].astype(str) + "_" + rare_features["total_flux_bin"].astype(str)
    return sample_bins.value_counts()


def _exclude_near_rare(candidates: pd.DataFrame, rare: pd.DataFrame, radius_arcsec: float) -> pd.DataFrame:
    raw_candidate_count = len(candidates)
    raw_rare_count = len(rare)
    candidates = validate_coordinates(
        candidates,
        "RA",
        "DEC",
        project_path("reports/metrics/invalid_coordinates_background_sampling.csv"),
        "invalid background candidate coordinates",
    )
    rare = validate_coordinates(
        rare,
        "ra_deg",
        "dec_deg",
        project_path("reports/matching/invalid_coordinates_rare_labels.csv"),
        "invalid rare label coordinates",
    )
    LOGGER.info("Background candidate coordinates valid: %d/%d", len(candidates), raw_candidate_count)
    LOGGER.info("Rare label coordinates valid for background exclusion: %d/%d", len(rare), raw_rare_count)
    if candidates.empty:
        return candidates
    if rare.empty:
        LOGGER.warning("No valid rare-label coordinates available for background exclusion.")
        return candidates.reset_index(drop=True)
    candidate_coords = SkyCoord(candidates["RA"].to_numpy() * u.deg, candidates["DEC"].to_numpy() * u.deg)
    rare_coords = SkyCoord(rare["ra_deg"].to_numpy() * u.deg, rare["dec_deg"].to_numpy() * u.deg)
    _, separation, _ = candidate_coords.match_to_catalog_sky(rare_coords)
    filtered = candidates.loc[separation > radius_arcsec * u.arcsec].reset_index(drop=True)
    LOGGER.info("Excluded %d candidates within %.2f arcsec of rare labels.", len(candidates) - len(filtered), radius_arcsec)
    return filtered


def _allocate_samples(rare_bin_counts: pd.Series, target_count: int) -> dict[str, int]:
    if rare_bin_counts.empty:
        return {}
    raw = rare_bin_counts / rare_bin_counts.sum() * target_count
    allocation = raw.astype(int)
    remainder = target_count - int(allocation.sum())
    if remainder > 0:
        fractional = (raw - allocation).sort_values(ascending=False)
        for bin_name in fractional.index[:remainder]:
            allocation.loc[bin_name] += 1
    return allocation.to_dict()


def _sample_by_bins(candidates: pd.DataFrame, allocation: dict[str, int], target_count: int, seed: int) -> pd.DataFrame:
    samples: list[pd.DataFrame] = []
    used_indices: set[int] = set()
    for bin_name, requested in allocation.items():
        pool = candidates.loc[candidates["sample_bin"] == bin_name]
        if pool.empty or requested <= 0:
            continue
        count = min(int(requested), len(pool))
        sample = pool.sample(n=count, random_state=seed)
        used_indices.update(sample.index.tolist())
        samples.append(sample)
    sampled_count = sum(len(sample) for sample in samples)
    if sampled_count < target_count:
        remaining = candidates.drop(index=list(used_indices), errors="ignore")
        top_up_count = min(target_count - sampled_count, len(remaining))
        if top_up_count > 0:
            samples.append(remaining.sample(n=top_up_count, random_state=seed))
    if not samples:
        return candidates.head(0).copy()
    return pd.concat(samples, ignore_index=True)


def build_background_set(config: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    candidates = pd.read_parquet(project_path(config["catalog"]["dr3_candidates"]))
    rare = pd.read_parquet(project_path(config["labels"]["rare_label_store"]))
    matched = pd.read_parquet(project_path(config["matching"]["matched_rare_labels"]))
    background_config = config["background"]
    rare_count = len(rare)
    target_count = min(5 * rare_count, int(background_config["max_background"]))
    radius_arcsec = float(background_config.get("exclude_radius_arcsec", 30.0))
    bins = int(background_config.get("quantile_bins", 5))
    seed = int(config["project"]["random_seed"])
    candidates = _candidate_bin_frame(candidates, bins)
    eligible = _exclude_near_rare(candidates, rare, radius_arcsec)
    rare_bin_counts = _rare_bin_counts(rare, matched, bins)
    allocation = _allocate_samples(rare_bin_counts, target_count)
    sampled = _sample_by_bins(eligible, allocation, target_count, seed)
    sampled = sampled.drop(columns=["major_axis_bin", "total_flux_bin", "sample_bin"], errors="ignore")
    sampled["family_label"] = "BACKGROUND"
    sampled["subtype_label"] = "EXTENDED_NON_TARGET"
    sampled["confidence_label"] = "NEGATIVE"
    hard_background = _load_human_rejected_background(config)
    if not hard_background.empty:
        sampled = pd.concat([hard_background, sampled], ignore_index=True)
        sampled = sampled.drop_duplicates("Source_Name", keep="first").reset_index(drop=True)
    summary = pd.DataFrame(
        [
            {
                "rare_count": rare_count,
                "target_background_count": target_count,
                "eligible_background_pool": len(eligible),
                "sampled_background_count": len(sampled),
                "hard_background_count": len(hard_background),
                "exclude_radius_arcsec": radius_arcsec,
                "quantile_bins": bins,
                "max_background": int(background_config["max_background"]),
            }
        ]
    )
    return sampled, summary


def _load_human_rejected_background(config: dict[str, Any]) -> pd.DataFrame:
    path_value = config.get("inference", {}).get("review_hard_background_output")
    if not path_value:
        return pd.DataFrame()
    path = project_path(path_value)
    if not path.exists():
        return pd.DataFrame()
    rejected = pd.read_parquet(path)
    if rejected.empty:
        return pd.DataFrame()
    output = pd.DataFrame()
    output["Source_Name"] = rejected["source_name"].fillna(rejected["source_id"]).astype(str)
    output["RA"] = pd.to_numeric(rejected["ra_deg"], errors="coerce")
    output["DEC"] = pd.to_numeric(rejected["dec_deg"], errors="coerce")
    for column in ["Total_flux", "Peak_flux", "Isl_rms", "major_axis", "minor_axis", "axis_ratio", "flux_ratio", "snr"]:
        if column in rejected.columns:
            output[column] = pd.to_numeric(rejected[column], errors="coerce")
        else:
            output[column] = pd.NA
    output["family_label"] = "BACKGROUND"
    output["subtype_label"] = "HARD_NEGATIVE_DR3"
    output["confidence_label"] = "NEGATIVE"
    return output.dropna(subset=["Source_Name", "RA", "DEC"]).reset_index(drop=True)


def write_outputs(background: pd.DataFrame, summary: pd.DataFrame, config: dict[str, Any]) -> None:
    output_path = project_path(config["background"]["output"])
    summary_path = project_path(config["background"]["summary"])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    background.to_parquet(output_path, index=False)
    summary.to_csv(summary_path, index=False)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build background examples from extended DR3 candidates.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--log-level", default="INFO")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    configure_logging(args.log_level)
    config = load_config(args.config)
    background, summary = build_background_set(config)
    write_outputs(background, summary, config)
    print(f"Wrote {len(background)} background candidates.")


if __name__ == "__main__":
    main()
