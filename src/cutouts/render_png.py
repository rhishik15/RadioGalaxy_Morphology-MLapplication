from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

from src.config import DEFAULT_CONFIG_PATH, load_config, project_path
from src.cutouts.fits_utils import extract_2d_image_from_fits, validate_fits
from src.cutouts.manifest import load_cutout_sources
from src.logging_utils import configure_logging
from src.validation.common import validate_image_file


LOGGER = logging.getLogger(__name__)


def _normalize(data: np.ndarray, config: dict[str, Any]) -> tuple[np.ndarray, float, float, float]:
    finite = np.isfinite(data)
    finite_fraction = float(finite.mean()) if data.size else 0.0
    if not finite.any():
        raise ValueError("No finite pixels available for rendering")
    finite_data = data[finite]
    vmin = float(np.percentile(finite_data, float(config["cutouts"]["percentile_vmin"])))
    vmax = float(np.percentile(finite_data, float(config["cutouts"]["percentile_vmax"])))
    if not np.isfinite(vmin) or not np.isfinite(vmax) or vmax <= vmin:
        raise ValueError(f"Invalid render percentile range: vmin={vmin}, vmax={vmax}")
    scaled = np.clip((data - vmin) / (vmax - vmin), 0.0, 1.0)
    scaled = np.nan_to_num(scaled, nan=0.0, posinf=1.0, neginf=0.0)
    stretch = str(config["cutouts"]["stretch"]).lower()
    if stretch == "linear":
        stretched = scaled
    elif stretch == "sqrt":
        stretched = np.sqrt(scaled)
    elif stretch == "log":
        stretched = np.log1p(100.0 * scaled) / np.log1p(100.0)
    elif stretch == "asinh":
        a = float(config["cutouts"]["asinh_a"])
        stretched = np.arcsinh(scaled / a) / np.arcsinh(1.0 / a)
    else:
        raise ValueError(f"Unsupported stretch mode: {stretch}")
    return np.clip(stretched, 0.0, 1.0), vmin, vmax, finite_fraction


def _write_png(norm: np.ndarray, path: Path, size: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    image = Image.fromarray((norm * 255.0).astype(np.uint8), mode="L")
    if image.size != (size, size):
        image = image.resize((size, size), Image.Resampling.LANCZOS)
    image.save(path)


def _render_one(row: pd.Series, config: dict[str, Any], overwrite: bool) -> tuple[dict[str, Any], dict[str, Any] | None]:
    fits_path = Path(row["fits_path"])
    model_path = Path(row["png_path"])
    hd_path = Path(row["png_hd_path"])
    preview_path = Path(row["png_preview_path"])
    base = {
        "source_id": row["source_id"],
        "fits_path": str(fits_path),
        "png_model_path": str(model_path),
        "png_hd_path": str(hd_path),
        "png_preview_path": str(preview_path),
        "stretch": config["cutouts"]["stretch"],
        "original_shape": None,
        "selected_hdu": None,
        "selected_plane": None,
        "axis_handling": None,
        "finite_pixel_fraction": None,
        "vmin": None,
        "vmax": None,
        "model_png_valid": False,
        "hd_png_valid": False,
        "preview_png_valid": False,
    }
    outputs = [
        (model_path, int(config["cutouts"]["image_size_model"]), bool(config["cutouts"]["save_png_model"])),
        (hd_path, int(config["cutouts"]["image_size_hd"]), bool(config["cutouts"]["save_png_hd"])),
        (preview_path, int(config["cutouts"]["image_size_preview"]), bool(config["cutouts"]["save_png_preview"])),
    ]
    if not overwrite and all(path.exists() for path, _, enabled in outputs if enabled):
        valid, _, error_message, diagnostics = validate_fits(fits_path, config)
        if valid:
            return {
                **base,
                "render_status": "EXISTS",
                "original_shape": diagnostics["image_shape_original"],
                "selected_hdu": diagnostics["selected_hdu"],
                "selected_plane": diagnostics["selected_plane"],
                "axis_handling": diagnostics["axis_handling"],
                "finite_pixel_fraction": diagnostics["finite_pixel_fraction"],
                "vmin": None,
                "vmax": None,
                **_validate_output_pngs(outputs),
                "error_message": None,
            }, None
        return {**base, "render_status": "FAILED", "error_message": error_message}, _missing_row(row, base, "invalid_fits", error_message)
    valid, error_type, error_message, diagnostics = validate_fits(fits_path, config)
    if not valid:
        return {**base, "render_status": "FAILED", "error_message": error_message}, _missing_row(row, base, error_type, error_message)
    try:
        data, metadata = extract_2d_image_from_fits(fits_path, config)
        norm, vmin, vmax, finite_fraction = _normalize(data, config)
        for path, size, enabled in outputs:
            if enabled:
                _write_png(norm, path, size)
        png_validation = _validate_output_pngs(outputs)
        invalid_pngs = [key for key, value in png_validation.items() if key.endswith("_png_valid") and not value]
        if invalid_pngs:
            raise ValueError(f"Rendered PNG validation failed: {invalid_pngs}")
    except Exception as exc:
        LOGGER.warning("Render failed for %s: %s", row["source_id"], exc)
        return {**base, "render_status": "FAILED", "error_message": str(exc)}, _missing_row(row, base, "render_failed", str(exc))
    return {
        **base,
        "render_status": "SUCCESS",
        "original_shape": metadata["original_shape"],
        "selected_hdu": metadata["selected_hdu"],
        "selected_plane": metadata["selected_plane"],
        "axis_handling": metadata["axis_handling"],
        "finite_pixel_fraction": finite_fraction,
        "vmin": vmin,
        "vmax": vmax,
        **png_validation,
        "error_message": None,
    }, None


def _validate_output_pngs(outputs: list[tuple[Path, int, bool]]) -> dict[str, bool | str | None]:
    names = ["model", "hd", "preview"]
    diagnostics: dict[str, bool | str | None] = {}
    for name, (path, size, enabled) in zip(names, outputs, strict=True):
        if not enabled:
            diagnostics[f"{name}_png_valid"] = True
            diagnostics[f"{name}_png_error"] = None
            continue
        valid, error, _ = validate_image_file(path, size)
        diagnostics[f"{name}_png_valid"] = valid
        diagnostics[f"{name}_png_error"] = error
    return diagnostics


def _missing_row(row: pd.Series, base: dict[str, Any], error_type: str | None, error_message: str | None) -> dict[str, Any]:
    return {
        "source_id": row["source_id"],
        "source_name": row["source_name"],
        "ra_deg": row["ra_deg"],
        "dec_deg": row["dec_deg"],
        "family_label": row["family_label"],
        "fits_path": base["fits_path"],
        "error_type": error_type,
        "error_message": error_message,
    }


def render_cutouts(config: dict[str, Any], overwrite: bool) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    sources = load_cutout_sources(config)
    render_rows: list[dict[str, Any]] = []
    missing_rows: list[dict[str, Any]] = []
    for _, row in tqdm(sources.iterrows(), total=len(sources), desc="Rendering PNG cutouts"):
        render_row, missing_row = _render_one(row, config, overwrite)
        render_rows.append(render_row)
        if missing_row is not None:
            missing_rows.append(missing_row)
    render = pd.DataFrame(render_rows)
    missing = pd.DataFrame(missing_rows)
    summary = pd.DataFrame(
        [
            {
                "total_sources": len(render),
                "render_success": int(render["render_status"].isin(["SUCCESS", "EXISTS"]).sum()),
                "render_failed": int((render["render_status"] == "FAILED").sum()),
                "stretch": config["cutouts"]["stretch"],
                "percentile_vmin": config["cutouts"]["percentile_vmin"],
                "percentile_vmax": config["cutouts"]["percentile_vmax"],
            }
        ]
    )
    return render, missing, summary


def write_outputs(render: pd.DataFrame, missing: pd.DataFrame, summary: pd.DataFrame, config: dict[str, Any]) -> None:
    render_path = project_path(config["cutouts"]["render_manifest"])
    missing_path = project_path(config["cutouts"]["missing_cutouts"])
    summary_path = project_path(config["cutouts"]["cutout_quality_summary"])
    render_path.parent.mkdir(parents=True, exist_ok=True)
    missing_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    render.to_csv(render_path, index=False)
    missing.to_csv(missing_path, index=False)
    summary.to_csv(summary_path, index=False)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Render morphology-preserving PNG cutouts from FITS files.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--log-level", default="INFO")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    configure_logging(args.log_level)
    config = load_config(args.config)
    render, missing, summary = render_cutouts(config, args.overwrite)
    write_outputs(render, missing, summary, config)
    print(f"Rendered {int(summary.loc[0, 'render_success'])}/{len(render)} cutout rows.")


if __name__ == "__main__":
    main()
