from __future__ import annotations

import argparse
import logging
from pathlib import Path
import string
from typing import Any

import pandas as pd
import requests
from tqdm import tqdm

from src.config import DEFAULT_CONFIG_PATH, load_config, project_path
from src.cutouts.fits_utils import validate_fits
from src.cutouts.manifest import load_cutout_sources
from src.logging_utils import configure_logging


LOGGER = logging.getLogger(__name__)

BAD_FITS_COLUMNS = [
    "source_id",
    "source_name",
    "ra_deg",
    "dec_deg",
    "family_label",
    "preferred_release",
    "fallback_release",
    "image_release",
    "attempted_releases",
    "attempted_release",
    "url",
    "http_status",
    "content_type",
    "file_size_bytes",
    "fits_path",
    "scale_arcmin",
    "error_type",
    "error_message",
]
SUPPORTED_PLACEHOLDERS = {
    "source_id",
    "source_name",
    "ra_deg",
    "dec_deg",
    "scale_arcmin",
    "size_arcmin",
    "scale_arcsec",
    "size_arcsec",
}


def _template_for_release(config: dict[str, Any], release: str) -> str:
    release_key = release.lower()
    template = config["cutouts"].get(f"{release_key}_download_url_template")
    if template is None and release.upper() == "DR3":
        template = config["cutouts"].get("download_url_template")
    if not template:
        raise ValueError(f"config.cutouts.{release_key}_download_url_template is not set")
    return str(template)


def _download_url(row: pd.Series, config: dict[str, Any], release: str) -> str:
    template = _template_for_release(config, release)
    scale_arcmin = float(row["scale_arcmin"])
    return template.format(
        source_id=row["source_id"],
        source_name=row["source_name"],
        ra_deg=float(row["ra_deg"]),
        dec_deg=float(row["dec_deg"]),
        scale_arcmin=scale_arcmin,
        size_arcmin=scale_arcmin,
        scale_arcsec=scale_arcmin * 60.0,
        size_arcsec=scale_arcmin * 60.0,
    )


def validate_download_template(config: dict[str, Any]) -> None:
    releases = {
        str(config["cutouts"].get("rare_primary_release", "DR3")).upper(),
        str(config["cutouts"].get("background_release", "DR3")).upper(),
    }
    fallback = config["cutouts"].get("rare_fallback_release")
    if fallback:
        releases.add(str(fallback).upper())
    for release in releases:
        _validate_one_template(_template_for_release(config, release), release)


def _validate_one_template(template: str, release: str) -> None:
    fields = {field for _, field, _, _ in string.Formatter().parse(str(template)) if field}
    unsupported = fields.difference(SUPPORTED_PLACEHOLDERS)
    if unsupported:
        raise ValueError(f"Unsupported {release} download URL placeholders: {sorted(unsupported)}")
    required = {"ra_deg", "dec_deg"}
    if not required.issubset(fields):
        raise ValueError(f"{release} download URL template must include {{ra_deg}} and {{dec_deg}}")
    if not ({"scale_arcmin", "size_arcmin"} & fields):
        raise ValueError(f"{release} download URL template must include {{scale_arcmin}} or {{size_arcmin}}")


def _release_sequence(row: pd.Series) -> list[str]:
    releases: list[str] = []
    for column in ["preferred_release", "fallback_release"]:
        value = row.get(column)
        if pd.isna(value) or value is None or str(value).strip() == "":
            continue
        release = str(value).upper()
        if release not in releases:
            releases.append(release)
    return releases or ["DR3"]


def _bad_row(base: dict[str, Any], release: str, error_type: str, error_message: str) -> dict[str, Any]:
    return {**base, "attempted_release": release, "error_type": error_type, "error_message": error_message}


def _download_one(row: pd.Series, config: dict[str, Any], overwrite: bool) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    fits_path = Path(row["fits_path"])
    fits_path.parent.mkdir(parents=True, exist_ok=True)
    base = {
        "source_id": row["source_id"],
        "source_name": row["source_name"],
        "ra_deg": row["ra_deg"],
        "dec_deg": row["dec_deg"],
        "family_label": row["family_label"],
        "preferred_release": row.get("preferred_release"),
        "fallback_release": row.get("fallback_release"),
        "image_release": None,
        "attempted_releases": None,
        "attempted_release": None,
        "url": None,
        "http_status": None,
        "content_type": None,
        "file_size_bytes": None,
        "fits_path": str(fits_path),
        "scale_arcmin": row["scale_arcmin"],
    }
    if fits_path.exists() and not overwrite:
        file_size = fits_path.stat().st_size
        valid, error_type, error_message, _ = validate_fits(fits_path, config)
        base["file_size_bytes"] = file_size
        previous_release = row.get("previous_image_release")
        source_release = row.get("image_release")
        if pd.notna(source_release):
            base["image_release"] = source_release
        elif pd.notna(previous_release):
            base["image_release"] = previous_release
        else:
            base["image_release"] = row.get("preferred_release")
        if valid:
            return {**base, "download_status": "EXISTS_VALID", "error_message": None}, []
        bad = _bad_row(base, str(base["image_release"] or "UNKNOWN"), str(error_type), str(error_message))
        return {**base, "download_status": "EXISTS_INVALID", "error_message": error_message}, [bad]
    failures: list[dict[str, Any]] = []
    releases = _release_sequence(row)
    for release in releases:
        tmp_path = fits_path.with_suffix(f".{release.lower()}.fits.tmp")
        attempt = {**base, "image_release": None, "attempted_release": release, "attempted_releases": ",".join(releases)}
        try:
            url = _download_url(row, config, release)
            attempt["url"] = url
            base["url"] = url
            base["attempted_release"] = release
            base["attempted_releases"] = ",".join(releases)
            base["image_release"] = release
            headers = {"User-Agent": str(config["cutouts"].get("user_agent", "rare-radio-morphology-lotss-dr3/0.1"))}
            timeout = float(config["cutouts"]["download_timeout_seconds"])
            max_bytes = config["cutouts"].get("max_download_bytes")
            max_bytes = None if max_bytes is None else int(max_bytes)
            with requests.get(url, headers=headers, timeout=timeout, stream=True) as response:
                attempt["http_status"] = response.status_code
                attempt["content_type"] = response.headers.get("Content-Type")
                base["http_status"] = response.status_code
                base["content_type"] = response.headers.get("Content-Type")
                if response.status_code != 200:
                    raise ValueError(f"HTTP status {response.status_code}")
                content_type = str(response.headers.get("Content-Type", "")).lower()
                if "html" in content_type or content_type.startswith("text/"):
                    raise ValueError(f"Unexpected response content type: {content_type}")
                written = 0
                with tmp_path.open("wb") as stream:
                    for chunk in response.iter_content(chunk_size=1024 * 256):
                        if not chunk:
                            continue
                        written += len(chunk)
                        if max_bytes is not None and written > max_bytes:
                            raise ValueError(f"Download exceeds max_download_bytes={max_bytes}")
                        stream.write(chunk)
                attempt["file_size_bytes"] = written
                base["file_size_bytes"] = written
                if written <= 0:
                    raise ValueError("Download response body was empty")
            valid, error_type, error_message, _ = validate_fits(tmp_path, config)
            if not valid:
                raise ValueError(f"{error_type}: {error_message}")
            tmp_path.replace(fits_path)
            return {**base, "download_status": "DOWNLOADED_VALID", "error_message": None}, failures
        except (OSError, requests.RequestException, ValueError) as exc:
            if tmp_path.exists():
                tmp_path.unlink()
            LOGGER.warning("Download failed for %s using %s: %s", row["source_id"], release, exc)
            failures.append(_bad_row(attempt, release, "download_failed", str(exc)))
    last_error = failures[-1]["error_message"] if failures else "No release attempts were made"
    return {**base, "image_release": None, "download_status": "FAILED", "error_message": last_error}, failures


def download_cutouts(config: dict[str, Any], overwrite: bool) -> tuple[pd.DataFrame, pd.DataFrame]:
    validate_download_template(config)
    sources = load_cutout_sources(config)
    if not overwrite:
        sources = _attach_previous_download_release(sources, config)
    manifest_rows: list[dict[str, Any]] = []
    bad_rows: list[dict[str, Any]] = []
    for _, row in tqdm(sources.iterrows(), total=len(sources), desc="Downloading FITS cutouts"):
        manifest_row, bad_attempts = _download_one(row, config, overwrite)
        manifest_rows.append(manifest_row)
        for bad_row in bad_attempts:
            bad_rows.append({column: bad_row.get(column) for column in BAD_FITS_COLUMNS})
    manifest = pd.DataFrame(manifest_rows)
    bad = pd.DataFrame(bad_rows, columns=BAD_FITS_COLUMNS)
    return manifest, bad


def _attach_previous_download_release(sources: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    manifest_path = project_path(config["cutouts"]["download_manifest"])
    sources = sources.copy()
    sources["previous_image_release"] = None
    if not manifest_path.exists():
        return sources
    previous = pd.read_csv(manifest_path)
    if not {"source_id", "image_release"}.issubset(previous.columns):
        return sources
    previous = previous[["source_id", "image_release"]].dropna(subset=["image_release"])
    previous = previous.drop_duplicates("source_id", keep="last").rename(columns={"image_release": "previous_image_release"})
    if previous.empty:
        return sources
    merged = sources.merge(previous, on="source_id", how="left", suffixes=("", "_previous"))
    if "previous_image_release_previous" in merged.columns:
        merged["previous_image_release"] = merged["previous_image_release_previous"].combine_first(merged["previous_image_release"])
        merged = merged.drop(columns=["previous_image_release_previous"])
    return merged


def write_outputs(manifest: pd.DataFrame, bad: pd.DataFrame, config: dict[str, Any]) -> None:
    manifest_path = project_path(config["cutouts"]["download_manifest"])
    bad_path = project_path(config["cutouts"]["bad_fits_files"])
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    bad_path.parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(manifest_path, index=False)
    bad.to_csv(bad_path, index=False)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Download and validate FITS cutouts for training sources.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--log-level", default="INFO")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    configure_logging(args.log_level)
    config = load_config(args.config)
    manifest, bad = download_cutouts(config, args.overwrite)
    write_outputs(manifest, bad, config)
    success_count = int(manifest["download_status"].isin(["EXISTS_VALID", "DOWNLOADED_VALID"]).sum())
    print(f"Valid FITS cutouts: {success_count}/{len(manifest)}.")


if __name__ == "__main__":
    main()
