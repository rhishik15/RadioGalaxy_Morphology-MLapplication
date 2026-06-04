from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
from PIL import Image, ImageDraw, ImageFont
from tqdm import tqdm

from src.config import DEFAULT_CONFIG_PATH, load_config, project_path
from src.cutouts.fits_utils import extract_2d_image_from_fits, validate_fits
from src.cutouts.render_png import _normalize, _write_png
from src.logging_utils import configure_logging


LOGGER = logging.getLogger(__name__)

RANKING_COLUMNS = [
    "source_id",
    "source_name",
    "ra_deg",
    "dec_deg",
    "predicted_family",
    "p_rare",
    "confidence",
    "inspection_priority",
]
REVIEW_COLUMNS = [
    "review_target_family",
    "family_review_score",
    "target_family_probability",
    "review_family_rank",
    "review_family_quota",
]
HUMAN_REVIEW_COLUMNS = [
    "review_status",
    "verified_family",
    "reviewer",
    "notes",
]


def _cutout_scale_arcmin(row: pd.Series, config: dict[str, Any]) -> float:
    cutout_config = config["cutouts"]
    default_scale = float(cutout_config["scale_arcmin"])
    if not bool(cutout_config.get("adaptive_scale", True)):
        return default_scale
    angular_size = row.get("major_axis")
    if pd.isna(angular_size):
        return default_scale
    scale = 3.0 * float(angular_size) / 60.0
    return max(float(cutout_config["min_scale_arcmin"]), min(float(cutout_config["max_scale_arcmin"]), scale))


def build_candidate_manifest(config: dict[str, Any], limit: int | None = None) -> pd.DataFrame:
    rankings_path = project_path(config["inference"]["rankings_output"])
    rankings = pd.read_parquet(rankings_path)
    if limit is not None:
        rankings = rankings.head(limit)
    if rankings.empty:
        raise ValueError(f"No ranked candidates found in {rankings_path}")
    missing = set(RANKING_COLUMNS).difference(rankings.columns)
    if missing:
        raise ValueError(f"Rankings missing required columns: {sorted(missing)}")
    manifest = rankings.copy()
    manifest["scale_arcmin"] = manifest.apply(lambda row: _cutout_scale_arcmin(row, config), axis=1)
    for column in ["ra_deg", "dec_deg", "p_rare", "confidence", "inspection_priority", "scale_arcmin"]:
        manifest[column] = pd.to_numeric(manifest[column], errors="coerce")
    manifest = manifest.dropna(subset=["source_id", "ra_deg", "dec_deg", "scale_arcmin"]).copy()
    inference = config["inference"]
    manifest["fits_path"] = manifest["source_id"].map(
        lambda source_id: str(project_path(inference["candidate_fits_dir"]) / f"{source_id}.fits")
    )
    manifest["png_path"] = manifest["source_id"].map(
        lambda source_id: str(project_path(inference["candidate_png_model_dir"]) / f"{source_id}.png")
    )
    manifest["png_hd_path"] = manifest["source_id"].map(
        lambda source_id: str(project_path(inference["candidate_png_hd_dir"]) / f"{source_id}.png")
    )
    manifest["png_preview_path"] = manifest["source_id"].map(
        lambda source_id: str(project_path(inference["candidate_png_preview_dir"]) / f"{source_id}.png")
    )
    output_columns = [
        *RANKING_COLUMNS,
        *REVIEW_COLUMNS,
        "p_MISC1",
        "p_MISC2_ORC",
        "p_GDDRG",
        "p_WINGED_CANDIDATE",
        "p_WINGED_CONFIRMED",
        "p_NAT",
        "p_WAT",
        "p_BACKGROUND",
        "snr",
        "flux_ratio",
        "major_axis",
        "axis_ratio",
        "scale_arcmin",
        "fits_path",
        "png_path",
        "png_hd_path",
        "png_preview_path",
    ]
    return manifest[[column for column in output_columns if column in manifest.columns]].reset_index(drop=True)


def _download_url(row: pd.Series, config: dict[str, Any]) -> str:
    template = str(config["cutouts"].get("dr3_download_url_template", config["cutouts"]["download_url_template"]))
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


def _download_one(row: pd.Series, config: dict[str, Any], overwrite: bool) -> tuple[dict[str, Any], dict[str, Any] | None]:
    fits_path = Path(row["fits_path"])
    fits_path.parent.mkdir(parents=True, exist_ok=True)
    base = {
        "source_id": row["source_id"],
        "source_name": row["source_name"],
        "ra_deg": row["ra_deg"],
        "dec_deg": row["dec_deg"],
        "predicted_family": row["predicted_family"],
        "p_rare": row["p_rare"],
        "fits_path": str(fits_path),
        "scale_arcmin": row["scale_arcmin"],
        "release": "DR3",
        "url": None,
        "http_status": None,
        "content_type": None,
        "file_size_bytes": None,
        "error_message": None,
    }
    if fits_path.exists() and not overwrite:
        valid, error_type, error_message, _ = validate_fits(fits_path, config)
        base["file_size_bytes"] = fits_path.stat().st_size
        if valid:
            return {**base, "download_status": "EXISTS_VALID"}, None
        bad = {**base, "error_type": error_type, "error_message": error_message}
        return {**base, "download_status": "EXISTS_INVALID", "error_message": error_message}, bad
    tmp_path = fits_path.with_suffix(".fits.tmp")
    try:
        url = _download_url(row, config)
        base["url"] = url
        headers = {"User-Agent": str(config["cutouts"].get("user_agent", "rare-radio-morphology-lotss-dr3/0.1"))}
        timeout = float(config["cutouts"]["download_timeout_seconds"])
        max_bytes = config["cutouts"].get("max_download_bytes")
        max_bytes = None if max_bytes is None else int(max_bytes)
        with requests.get(url, headers=headers, timeout=timeout, stream=True) as response:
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
            base["file_size_bytes"] = written
            if written <= 0:
                raise ValueError("Download response body was empty")
        valid, error_type, error_message, _ = validate_fits(tmp_path, config)
        if not valid:
            raise ValueError(f"{error_type}: {error_message}")
        tmp_path.replace(fits_path)
        return {**base, "download_status": "DOWNLOADED_VALID"}, None
    except (OSError, requests.RequestException, ValueError) as exc:
        if tmp_path.exists():
            tmp_path.unlink()
        LOGGER.warning("Candidate cutout download failed for %s: %s", row["source_id"], exc)
        bad = {**base, "error_type": "download_failed", "error_message": str(exc)}
        return {**base, "download_status": "FAILED", "error_message": str(exc)}, bad


def download_candidate_cutouts(
    manifest: pd.DataFrame,
    config: dict[str, Any],
    overwrite: bool,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows: list[dict[str, Any]] = []
    bad_rows: list[dict[str, Any]] = []
    for _, row in tqdm(manifest.iterrows(), total=len(manifest), desc="Downloading candidate cutouts"):
        download_row, bad_row = _download_one(row, config, overwrite)
        rows.append(download_row)
        if bad_row is not None:
            bad_rows.append(bad_row)
    return pd.DataFrame(rows), pd.DataFrame(bad_rows)


def _render_one(row: pd.Series, config: dict[str, Any], overwrite: bool) -> tuple[dict[str, Any], dict[str, Any] | None]:
    fits_path = Path(row["fits_path"])
    model_path = Path(row["png_path"])
    hd_path = Path(row["png_hd_path"])
    preview_path = Path(row["png_preview_path"])
    base = {
        "source_id": row["source_id"],
        "source_name": row["source_name"],
        "predicted_family": row["predicted_family"],
        "p_rare": row["p_rare"],
        "fits_path": str(fits_path),
        "png_path": str(model_path),
        "png_hd_path": str(hd_path),
        "png_preview_path": str(preview_path),
        "render_status": None,
        "image_shape_original": None,
        "finite_pixel_fraction": None,
        "vmin": None,
        "vmax": None,
        "stretch": config["cutouts"]["stretch"],
        "error_message": None,
    }
    outputs = [
        (model_path, int(config["cutouts"]["image_size_model"])),
        (hd_path, int(config["cutouts"]["image_size_hd"])),
        (preview_path, int(config["cutouts"]["image_size_preview"])),
    ]
    if not overwrite and all(path.exists() for path, _ in outputs):
        valid, _, error_message, diagnostics = validate_fits(fits_path, config)
        if valid:
            return {
                **base,
                "render_status": "EXISTS",
                "image_shape_original": diagnostics["image_shape_original"],
                "finite_pixel_fraction": diagnostics["finite_pixel_fraction"],
            }, None
        return {**base, "render_status": "FAILED", "error_message": error_message}, _missing_row(row, base, "invalid_fits", error_message)
    valid, error_type, error_message, diagnostics = validate_fits(fits_path, config)
    if not valid:
        return {**base, "render_status": "FAILED", "error_message": error_message}, _missing_row(row, base, error_type, error_message)
    try:
        data, metadata = extract_2d_image_from_fits(fits_path, config)
        norm, vmin, vmax, finite_fraction = _normalize(data, config)
        for path, size in outputs:
            _write_png(norm, path, size)
        return {
            **base,
            "render_status": "SUCCESS",
            "image_shape_original": metadata["image_shape_original"],
            "finite_pixel_fraction": finite_fraction,
            "vmin": vmin,
            "vmax": vmax,
        }, None
    except Exception as exc:
        LOGGER.warning("Candidate rendering failed for %s: %s", row["source_id"], exc)
        return {**base, "render_status": "FAILED", "error_message": str(exc)}, _missing_row(row, base, "render_failed", str(exc))


def _missing_row(row: pd.Series, base: dict[str, Any], error_type: str | None, error_message: str | None) -> dict[str, Any]:
    return {
        "source_id": row["source_id"],
        "source_name": row["source_name"],
        "ra_deg": row["ra_deg"],
        "dec_deg": row["dec_deg"],
        "predicted_family": row["predicted_family"],
        "p_rare": row["p_rare"],
        "fits_path": base["fits_path"],
        "error_type": error_type,
        "error_message": error_message,
    }


def render_candidate_cutouts(
    manifest: pd.DataFrame,
    config: dict[str, Any],
    overwrite: bool,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows: list[dict[str, Any]] = []
    missing_rows: list[dict[str, Any]] = []
    for _, row in tqdm(manifest.iterrows(), total=len(manifest), desc="Rendering candidate cutouts"):
        render_row, missing_row = _render_one(row, config, overwrite)
        rows.append(render_row)
        if missing_row is not None:
            missing_rows.append(missing_row)
    return pd.DataFrame(rows), pd.DataFrame(missing_rows)


def _font(size: int) -> ImageFont.ImageFont:
    try:
        return ImageFont.truetype("Arial.ttf", size)
    except OSError:
        return ImageFont.load_default()


def build_contact_sheet(inspection: pd.DataFrame, config: dict[str, Any], output_path: Path | None = None) -> Path:
    available = inspection.loc[inspection["render_status"].isin(["SUCCESS", "EXISTS"])].copy()
    if available.empty:
        raise ValueError("No rendered candidate PNGs are available for contact sheet")
    columns = int(config["reporting"]["contact_sheet_columns"])
    thumb_px = int(config["reporting"]["contact_sheet_thumb_px"])
    label_height = 74
    tile_width = thumb_px
    tile_height = thumb_px + label_height
    rows = int(np.ceil(len(available) / columns))
    sheet = Image.new("RGB", (columns * tile_width, rows * tile_height), color="white")
    title_font = _font(13)
    small_font = _font(11)
    for index, (_, row) in enumerate(available.iterrows()):
        x = (index % columns) * tile_width
        y = (index // columns) * tile_height
        image = Image.open(row["png_preview_path"]).convert("RGB").resize((thumb_px, thumb_px), Image.Resampling.LANCZOS)
        sheet.paste(image, (x, y))
        draw = ImageDraw.Draw(sheet)
        label_y = y + thumb_px + 4
        draw.text((x + 4, label_y), str(row["predicted_family"])[:24], fill="black", font=title_font)
        draw.text((x + 4, label_y + 18), f"p_rare={float(row['p_rare']):.3f} conf={float(row['confidence']):.3f}", fill="black", font=small_font)
        draw.text((x + 4, label_y + 35), str(row["source_name"])[:32], fill="black", font=small_font)
        draw.text((x + 4, label_y + 52), f"RA={float(row['ra_deg']):.4f} DEC={float(row['dec_deg']):.4f}", fill="black", font=small_font)
    if output_path is None:
        output_path = project_path(config["inference"]["candidate_contact_sheet"])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output_path)
    return output_path


def build_contact_sheets(inspection: pd.DataFrame, config: dict[str, Any]) -> list[Path]:
    paths = [build_contact_sheet(inspection, config)]
    if "review_target_family" not in inspection.columns:
        return paths
    output_dir = project_path(config["inference"]["candidate_contact_sheets_dir"])
    for family, family_frame in inspection.groupby("review_target_family", dropna=False):
        family_name = str(family)
        path = output_dir / f"{family_name}.png"
        paths.append(build_contact_sheet(family_frame, config, path))
    return paths


def build_review_template(inspection: pd.DataFrame) -> pd.DataFrame:
    output = inspection.copy()
    for column in HUMAN_REVIEW_COLUMNS:
        output[column] = ""
    preferred_columns = [
        "source_id",
        "source_name",
        "ra_deg",
        "dec_deg",
        "review_target_family",
        "family_review_score",
        "target_family_probability",
        "review_family_rank",
        "review_family_quota",
        "predicted_family",
        "p_rare",
        "p_MISC1",
        "p_MISC2_ORC",
        "p_GDDRG",
        "p_WINGED_CANDIDATE",
        "p_WINGED_CONFIRMED",
        "p_NAT",
        "p_WAT",
        "p_BACKGROUND",
        "confidence",
        "inspection_priority",
        "snr",
        "flux_ratio",
        "major_axis",
        "axis_ratio",
        "download_status",
        "render_status",
        "fits_path",
        "png_path",
        "png_hd_path",
        "png_preview_path",
        *HUMAN_REVIEW_COLUMNS,
    ]
    columns = [column for column in preferred_columns if column in output.columns]
    return output[columns]


def write_outputs(
    manifest: pd.DataFrame,
    downloads: pd.DataFrame,
    bad: pd.DataFrame,
    renders: pd.DataFrame,
    missing: pd.DataFrame,
    inspection: pd.DataFrame,
    review_template: pd.DataFrame,
    config: dict[str, Any],
) -> None:
    output_paths = {
        "manifest": project_path(config["inference"]["candidate_cutout_manifest"]),
        "downloads": project_path(config["inference"]["candidate_download_manifest"]),
        "bad": project_path(config["inference"]["candidate_bad_fits_files"]),
        "renders": project_path(config["inference"]["candidate_render_manifest"]),
        "missing": project_path(config["inference"]["candidate_missing_cutouts"]),
        "inspection": project_path(config["inference"]["candidate_inspection_manifest"]),
        "review_template": project_path(config["inference"]["review_template_csv"]),
    }
    for path in output_paths.values():
        path.parent.mkdir(parents=True, exist_ok=True)
    manifest.to_parquet(output_paths["manifest"], index=False)
    downloads.to_csv(output_paths["downloads"], index=False)
    bad.to_csv(output_paths["bad"], index=False)
    renders.to_csv(output_paths["renders"], index=False)
    missing.to_csv(output_paths["missing"], index=False)
    inspection.to_csv(output_paths["inspection"], index=False)
    review_template.to_csv(output_paths["review_template"], index=False)


def build_candidate_cutouts(config: dict[str, Any], overwrite: bool, limit: int | None) -> tuple[pd.DataFrame, Path]:
    manifest = build_candidate_manifest(config, limit=limit)
    downloads, bad = download_candidate_cutouts(manifest, config, overwrite=overwrite)
    renders, missing = render_candidate_cutouts(manifest, config, overwrite=overwrite)
    inspection = manifest.merge(
        downloads[["source_id", "download_status"]],
        on="source_id",
        how="left",
    ).merge(
        renders[["source_id", "render_status"]],
        on="source_id",
        how="left",
    )
    review_template = build_review_template(inspection)
    contact_sheet_paths = build_contact_sheets(inspection, config)
    write_outputs(manifest, downloads, bad, renders, missing, inspection, review_template, config)
    return inspection, contact_sheet_paths[0]


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Download and render ranked DR3 candidate cutouts for inspection.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--log-level", default="INFO")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    configure_logging(args.log_level)
    config = load_config(args.config)
    inspection, contact_sheet_path = build_candidate_cutouts(config, overwrite=args.overwrite, limit=args.limit)
    rendered = int(inspection["render_status"].isin(["SUCCESS", "EXISTS"]).sum())
    print(f"Prepared {rendered}/{len(inspection)} ranked candidate cutouts.")
    print(f"Wrote candidate contact sheet to {contact_sheet_path}.")


if __name__ == "__main__":
    main()
