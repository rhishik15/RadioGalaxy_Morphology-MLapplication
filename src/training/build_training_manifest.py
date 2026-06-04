from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import pandas as pd

from src.config import DEFAULT_CONFIG_PATH, load_config, project_path
from src.cutouts.manifest import TRAINING_MANIFEST_COLUMNS, load_cutout_sources, path_columns_as_strings
from src.logging_utils import configure_logging
from src.validation.common import allowed_family_labels, validate_image_file


def build_training_manifest(config: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    sources = load_cutout_sources(config)
    download_path = project_path(config["cutouts"]["download_manifest"])
    render_path = project_path(config["cutouts"]["render_manifest"])
    downloads = pd.read_csv(download_path) if download_path.exists() else pd.DataFrame(columns=["source_id", "download_status"])
    renders = pd.read_csv(render_path) if render_path.exists() else pd.DataFrame(columns=["source_id", "render_status"])
    download_key = ["source_id"]
    download_columns = ["source_id", "download_status"]
    if "fits_path" in downloads.columns:
        download_key.append("fits_path")
        download_columns.append("fits_path")
    if "image_release" in downloads.columns:
        download_columns.append("image_release")
    manifest = sources.merge(downloads[download_columns], on=download_key, how="left", suffixes=("", "_download"))
    if "image_release_download" in manifest.columns:
        manifest["image_release"] = manifest["image_release_download"].combine_first(manifest["image_release"])
        manifest = manifest.drop(columns=["image_release_download"])
    render_key = ["source_id"]
    render_columns = ["source_id", "render_status"]
    if "png_model_path" in renders.columns:
        renders = renders.rename(columns={"png_model_path": "png_path"})
    if "png_path" in renders.columns:
        render_key.append("png_path")
        render_columns.append("png_path")
    manifest = manifest.merge(renders[render_columns], on=render_key, how="left")
    manifest["cutout_status"] = manifest["download_status"].fillna("MISSING_DOWNLOAD_REPORT")
    manifest["render_status"] = manifest["render_status"].fillna("MISSING_RENDER_REPORT")
    manifest = path_columns_as_strings(manifest)
    manifest["exclusion_reason"] = ""
    duplicate_source_id = manifest["source_id"].duplicated(keep=False)
    manifest.loc[duplicate_source_id, "exclusion_reason"] = manifest.loc[duplicate_source_id, "exclusion_reason"].map(
        lambda value: _join_reason(value, "duplicate_source_id")
    )
    allowed = set(allowed_family_labels(config))
    missing_label = manifest[["family_label", "subtype_label", "confidence_label"]].isna().any(axis=1)
    invalid_family = ~manifest["family_label"].isin(allowed)
    manifest.loc[missing_label, "exclusion_reason"] = manifest.loc[missing_label, "exclusion_reason"].map(
        lambda value: _join_reason(value, "missing_required_label")
    )
    manifest.loc[invalid_family, "exclusion_reason"] = manifest.loc[invalid_family, "exclusion_reason"].map(
        lambda value: _join_reason(value, "invalid_family_label")
    )
    invalid_render = ~manifest["render_status"].isin(["SUCCESS", "EXISTS"])
    manifest.loc[invalid_render, "exclusion_reason"] = manifest.loc[invalid_render, "exclusion_reason"].map(
        lambda value: _join_reason(value, "invalid_render_status")
    )
    expected_size = int(config["cutouts"]["image_size_model"])
    for index, row in manifest.iterrows():
        reasons: list[str] = []
        fits_path = Path(row["fits_path"])
        if not fits_path.exists():
            reasons.append("missing_fits")
        png_path = Path(row["png_path"])
        valid_png, png_error, _ = validate_image_file(png_path, expected_size)
        if not valid_png:
            reasons.append(f"invalid_model_png:{png_error}")
        for reason in reasons:
            manifest.at[index, "exclusion_reason"] = _join_reason(manifest.at[index, "exclusion_reason"], reason)
    included = manifest.loc[manifest["exclusion_reason"].eq("")].copy()
    excluded = manifest.loc[~manifest["exclusion_reason"].eq("")].copy()
    return included[TRAINING_MANIFEST_COLUMNS], excluded


def write_outputs(manifest: pd.DataFrame, excluded: pd.DataFrame, config: dict[str, Any]) -> None:
    output_path = project_path(config["training"]["rare_training_manifest"])
    excluded_path = project_path(config["cutouts"]["excluded_training_manifest"])
    summary_path = project_path(config["cutouts"].get("training_manifest_quality_summary", "reports/cutouts/training_manifest_quality_summary.csv"))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    excluded_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    manifest.to_parquet(output_path, index=False)
    excluded.to_csv(excluded_path, index=False)
    summary = _quality_summary(manifest, excluded)
    summary.to_csv(summary_path, index=False)


def _join_reason(value: object, reason: str) -> str:
    current = "" if pd.isna(value) else str(value)
    if not current:
        return reason
    if reason in current.split(";"):
        return current
    return f"{current};{reason}"


def _quality_summary(included: pd.DataFrame, excluded: pd.DataFrame) -> pd.DataFrame:
    rows = [
        {"metric": "included_rows", "value": len(included)},
        {"metric": "excluded_rows", "value": len(excluded)},
    ]
    if not excluded.empty and "exclusion_reason" in excluded.columns:
        reasons = excluded["exclusion_reason"].astype(str).str.split(";").explode()
        for reason, count in reasons.value_counts().items():
            rows.append({"metric": f"excluded:{reason}", "value": int(count)})
    if "family_label" in included.columns:
        for label, count in included["family_label"].value_counts().items():
            rows.append({"metric": f"included_family:{label}", "value": int(count)})
    return pd.DataFrame(rows)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build the final rare morphology training manifest.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--log-level", default="INFO")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    configure_logging(args.log_level)
    config = load_config(args.config)
    manifest, excluded = build_training_manifest(config)
    write_outputs(manifest, excluded, config)
    print(f"Wrote {len(manifest)} training rows; excluded {len(excluded)} rows without valid model PNGs.")


if __name__ == "__main__":
    main()
