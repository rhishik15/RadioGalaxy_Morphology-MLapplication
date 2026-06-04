from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pandas as pd

from src.config import project_path


TRAINING_MANIFEST_COLUMNS = [
    "source_id",
    "source_name",
    "ra_deg",
    "dec_deg",
    "family_label",
    "subtype_label",
    "confidence_label",
    "source_file",
    "is_background",
    "fits_path",
    "png_path",
    "png_hd_path",
    "png_preview_path",
    "cutout_status",
    "render_status",
    "preferred_release",
    "fallback_release",
    "image_release",
    "snr",
    "flux_ratio",
    "major_axis",
    "minor_axis",
    "axis_ratio",
    "Total_flux",
    "Peak_flux",
    "Isl_rms",
    "angular_size_arcsec",
    "linear_size_kpc",
    "orientation",
    "raw_comment",
]


def sanitize_source_id(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.+-]+", "_", value.strip())
    cleaned = re.sub(r"_+", "_", cleaned).strip("_")
    return cleaned or "UNKNOWN"


def stable_source_id(row: pd.Series) -> str:
    family = sanitize_source_id(str(row.get("family_label") or "UNKNOWN"))
    source_name = row.get("source_name")
    if pd.notna(source_name) and str(source_name).strip():
        suffix = sanitize_source_id(str(source_name))
    else:
        suffix = sanitize_source_id(f"{float(row['ra_deg']):.6f}_{float(row['dec_deg']):.6f}")
    return f"{family}_{suffix}"


def cutout_scale_arcmin(row: pd.Series, config: dict[str, Any]) -> float:
    cutout_config = config["cutouts"]
    default_scale = float(cutout_config["scale_arcmin"])
    if not bool(cutout_config.get("adaptive_scale", True)):
        return default_scale
    angular_size = row.get("angular_size_arcsec")
    if pd.isna(angular_size):
        return default_scale
    scale = 3.0 * float(angular_size) / 60.0
    return max(float(cutout_config["min_scale_arcmin"]), min(float(cutout_config["max_scale_arcmin"]), scale))


def _match_key(frame: pd.DataFrame) -> pd.Series:
    if "ra_deg" in frame.columns:
        ra = pd.to_numeric(frame["ra_deg"], errors="coerce").round(8).astype("string").fillna("")
    else:
        ra = pd.Series("", index=frame.index)
    if "dec_deg" in frame.columns:
        dec = pd.to_numeric(frame["dec_deg"], errors="coerce").round(8).astype("string").fillna("")
    else:
        dec = pd.Series("", index=frame.index)
    return (
        frame["family_label"].astype(str)
        + "|"
        + frame["source_file"].fillna("").astype(str)
        + "|"
        + frame["source_name"].fillna("").astype(str)
        + "|"
        + ra.astype(str)
        + "|"
        + dec.astype(str)
    )


def _matched_feature_table(config: dict[str, Any]) -> pd.DataFrame:
    matched_path = project_path(config["matching"]["matched_rare_labels"])
    if not matched_path.exists():
        return pd.DataFrame(columns=["_rare_match_key"])
    matched = pd.read_parquet(matched_path)
    if matched.empty:
        return pd.DataFrame(columns=["_rare_match_key"])
    matched = matched.copy()
    matched["_rare_match_key"] = _match_key(matched)
    columns = [
        "_rare_match_key",
        "dr3_snr",
        "dr3_flux_ratio",
        "dr3_major_axis",
        "dr3_minor_axis",
        "dr3_axis_ratio",
        "dr3_Total_flux",
        "dr3_Peak_flux",
        "dr3_Isl_rms",
        "match_sep_arcsec",
        "dr3_Source_Name",
    ]
    existing = [column for column in columns if column in matched.columns]
    return matched[existing].drop_duplicates("_rare_match_key", keep="first")


def _normalize_rare(rare: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    rare = rare.copy()
    rare["_rare_match_key"] = _match_key(rare)
    matched = _matched_feature_table(config)
    rare = rare.merge(matched, on="_rare_match_key", how="left")
    output = pd.DataFrame()
    output["source_name"] = rare["source_name"]
    output["ra_deg"] = rare["ra_deg"]
    output["dec_deg"] = rare["dec_deg"]
    output["family_label"] = rare["family_label"]
    output["subtype_label"] = rare["subtype_label"]
    output["confidence_label"] = rare["confidence_label"]
    output["source_file"] = rare.get("source_file")
    output["is_background"] = False
    output["preferred_release"] = str(config["cutouts"].get("rare_primary_release", "DR3")).upper()
    output["fallback_release"] = config["cutouts"].get("rare_fallback_release", "DR2")
    output["fallback_release"] = output["fallback_release"].map(lambda value: None if pd.isna(value) else str(value).upper())
    output["image_release"] = output["preferred_release"]
    output["snr"] = rare.get("dr3_snr")
    output["flux_ratio"] = rare.get("dr3_flux_ratio")
    output["major_axis"] = rare.get("dr3_major_axis")
    output["minor_axis"] = rare.get("dr3_minor_axis")
    output["axis_ratio"] = rare.get("dr3_axis_ratio")
    output["Total_flux"] = rare.get("dr3_Total_flux")
    output["Peak_flux"] = rare.get("dr3_Peak_flux")
    output["Isl_rms"] = rare.get("dr3_Isl_rms")
    output["angular_size_arcsec"] = rare.get("angular_size_arcsec")
    output["linear_size_kpc"] = rare.get("linear_size_kpc")
    output["orientation"] = rare.get("orientation")
    output["raw_comment"] = rare.get("raw_comment")
    return output


def _normalize_background(background: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    output = pd.DataFrame()
    output["source_name"] = background["Source_Name"]
    output["ra_deg"] = background["RA"]
    output["dec_deg"] = background["DEC"]
    output["family_label"] = background["family_label"]
    output["subtype_label"] = background["subtype_label"]
    output["confidence_label"] = background["confidence_label"]
    output["source_file"] = None
    output["is_background"] = True
    output["preferred_release"] = str(config["cutouts"].get("background_release", "DR3")).upper()
    output["fallback_release"] = None
    output["image_release"] = output["preferred_release"]
    output["snr"] = background.get("snr")
    output["flux_ratio"] = background.get("flux_ratio")
    output["major_axis"] = background.get("major_axis")
    output["minor_axis"] = background.get("minor_axis")
    output["axis_ratio"] = background.get("axis_ratio")
    output["Total_flux"] = background.get("Total_flux")
    output["Peak_flux"] = background.get("Peak_flux")
    output["Isl_rms"] = background.get("Isl_rms")
    output["angular_size_arcsec"] = background.get("major_axis")
    output["linear_size_kpc"] = None
    output["orientation"] = None
    output["raw_comment"] = None
    return output


def load_cutout_sources(config: dict[str, Any]) -> pd.DataFrame:
    rare_source_mode = str(config["cutouts"].get("rare_source_mode", "all_labels")).lower()
    if rare_source_mode == "all_labels":
        rare = pd.read_parquet(project_path(config["labels"]["rare_label_store"]))
    elif rare_source_mode == "matched_only":
        rare = pd.read_parquet(project_path(config["matching"]["matched_rare_labels"]))
    else:
        raise ValueError(f"Unsupported cutouts.rare_source_mode: {rare_source_mode}")
    background = pd.read_parquet(project_path(config["background"]["output"]))
    rows = pd.concat([_normalize_rare(rare, config), _normalize_background(background, config)], ignore_index=True)
    rows["source_id"] = rows.apply(stable_source_id, axis=1)
    duplicated = rows["source_id"].duplicated(keep=False)
    if duplicated.any():
        counters = rows.groupby("source_id").cumcount()
        needs_suffix = duplicated & counters.gt(0)
        rows.loc[needs_suffix, "source_id"] = rows.loc[needs_suffix, "source_id"] + "_" + counters.loc[needs_suffix].astype(str)
    rows["scale_arcmin"] = rows.apply(lambda row: cutout_scale_arcmin(row, config), axis=1)
    rows["fits_path"] = rows.apply(lambda row: str(_release_path(config["cutouts"]["fits_dir"], row, ".fits")), axis=1)
    rows["png_path"] = rows.apply(lambda row: str(_release_path(config["cutouts"]["png_model_dir"], row, ".png")), axis=1)
    rows["png_hd_path"] = rows.apply(lambda row: str(_release_path(config["cutouts"]["png_hd_dir"], row, ".png")), axis=1)
    rows["png_preview_path"] = rows.apply(lambda row: str(_release_path(config["cutouts"]["png_preview_dir"], row, ".png")), axis=1)
    return rows


def _release_path(base_dir: str, row: pd.Series, suffix: str) -> Path:
    release = row.get("image_release")
    if pd.isna(release) or release is None or str(release).strip() == "":
        release = row.get("preferred_release", "UNKNOWN")
    release_dir = str(release).strip().lower() or "unknown"
    return project_path(base_dir) / release_dir / f"{row['source_id']}{suffix}"


def path_columns_as_strings(frame: pd.DataFrame) -> pd.DataFrame:
    output = frame.copy()
    for column in ["fits_path", "png_path", "png_hd_path", "png_preview_path"]:
        if column in output.columns:
            output[column] = output[column].map(lambda value: str(Path(value)) if pd.notna(value) else value)
    return output
