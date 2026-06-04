from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from astropy.io import fits


def extract_2d_image_from_fits(path: Path, config: dict[str, Any] | None = None) -> tuple[np.ndarray, dict[str, Any]]:
    allow_unknown = bool((config or {}).get("cutouts", {}).get("allow_unknown_axis_first_plane", False))
    with fits.open(path, memmap=True) as hdul:
        errors: list[str] = []
        for hdu_index, hdu in enumerate(hdul):
            if hdu.data is not None:
                try:
                    data = np.asarray(hdu.data, dtype=float)
                except (TypeError, ValueError) as exc:
                    errors.append(f"HDU {hdu_index}: non-numeric image data: {exc}")
                    continue
                if data.size == 0:
                    errors.append(f"HDU {hdu_index}: empty image data")
                    continue
                header = dict(hdu.header)
                image, metadata = _select_2d_plane(data, header, hdu_index, allow_unknown)
                _validate_image_pixels(image)
                return image, metadata
    raise ValueError("No valid numeric image data HDU found" + (f": {'; '.join(errors)}" if errors else ""))


def extract_image_data(path: Path) -> tuple[np.ndarray, dict[str, Any]]:
    image, metadata = extract_2d_image_from_fits(path)
    return image, metadata


def validate_fits(path: Path, config: dict[str, Any] | None = None) -> tuple[bool, str | None, str | None, dict[str, Any]]:
    diagnostics: dict[str, Any] = {
        "image_shape_original": None,
        "finite_pixel_fraction": None,
        "has_wcs": None,
        "selected_hdu": None,
        "selected_plane": None,
        "axis_handling": None,
        "warning_message": None,
    }
    if not path.exists():
        return False, "missing_file", "FITS file does not exist", diagnostics
    try:
        data, metadata = extract_2d_image_from_fits(path, config)
    except Exception as exc:
        return False, "unreadable_fits", str(exc), diagnostics
    diagnostics.update(metadata)
    diagnostics["has_wcs"] = any(key in metadata.get("header_keys", []) for key in ["CTYPE1", "CTYPE2", "CRVAL1", "CRVAL2"])
    if data.size == 0:
        return False, "empty_image", "Image data is empty", diagnostics
    finite = np.isfinite(data)
    diagnostics["finite_pixel_fraction"] = float(finite.mean())
    if not finite.any():
        return False, "no_finite_pixels", "Image has no finite pixels", diagnostics
    finite_data = data[finite]
    if np.all(finite_data == 0):
        return False, "all_zero_image", "Image finite pixels are all zero", diagnostics
    if float(np.nanmax(finite_data) - np.nanmin(finite_data)) <= 0.0:
        return False, "zero_dynamic_range", "Image has zero dynamic range", diagnostics
    return True, None, None, diagnostics


def _select_2d_plane(data: np.ndarray, header: dict[str, Any], hdu_index: int, allow_unknown: bool) -> tuple[np.ndarray, dict[str, Any]]:
    original_shape = tuple(data.shape)
    squeezed = np.squeeze(data)
    metadata: dict[str, Any] = {
        "selected_hdu": hdu_index,
        "original_shape": str(original_shape),
        "image_shape_original": str(original_shape),
        "selected_plane": "direct",
        "axis_handling": "direct_2d",
        "warning_message": None,
        "header_keys": list(header.keys()),
    }
    if squeezed.ndim == 2:
        return squeezed, metadata
    if squeezed.ndim not in {3, 4}:
        raise ValueError(f"Image data is not reducible to 2D safely: shape={original_shape}")

    indexer: list[int | slice] = [slice(None)] * squeezed.ndim
    selected: list[str] = []
    leading_axes = squeezed.ndim - 2
    for data_axis in range(leading_axes):
        fits_axis = squeezed.ndim - data_axis
        ctype = str(header.get(f"CTYPE{fits_axis}", "")).upper()
        if "STOKES" in ctype:
            plane_index = _stokes_i_index(header, fits_axis, squeezed.shape[data_axis])
            indexer[data_axis] = plane_index
            selected.append(f"STOKES={plane_index}")
        elif any(token in ctype for token in ("FREQ", "VELO", "VRAD", "WAVE")):
            indexer[data_axis] = 0
            selected.append(f"{ctype or 'SPECTRAL'}=0")
        elif squeezed.shape[data_axis] == 1:
            indexer[data_axis] = 0
            selected.append(f"singleton_axis_{fits_axis}=0")
        elif allow_unknown:
            indexer[data_axis] = 0
            selected.append(f"unknown_axis_{fits_axis}=0")
            metadata["warning_message"] = "Unknown FITS axis semantics; selected first plane by config override."
        else:
            raise ValueError(f"Unknown FITS axis semantics for axis {fits_axis}; shape={original_shape}")
    image = squeezed[tuple(indexer)]
    if image.ndim != 2:
        raise ValueError(f"Selected FITS plane is not 2D: shape={image.shape}")
    metadata["selected_plane"] = ",".join(selected)
    metadata["axis_handling"] = "semantic_plane_selection"
    return image, metadata


def _stokes_i_index(header: dict[str, Any], fits_axis: int, axis_length: int) -> int:
    crval = float(header.get(f"CRVAL{fits_axis}", 1.0))
    crpix = float(header.get(f"CRPIX{fits_axis}", 1.0))
    cdelt = float(header.get(f"CDELT{fits_axis}", 1.0))
    values = [crval + (index + 1 - crpix) * cdelt for index in range(axis_length)]
    if 1.0 in values:
        return values.index(1.0)
    return 0


def _validate_image_pixels(data: np.ndarray) -> None:
    finite = np.isfinite(data)
    if data.size == 0:
        raise ValueError("Image data is empty")
    if not finite.any():
        raise ValueError("Image has no finite pixels")
    finite_data = data[finite]
    if np.all(finite_data == 0):
        raise ValueError("Image finite pixels are all zero")
    if float(np.nanmax(finite_data) - np.nanmin(finite_data)) <= 0.0:
        raise ValueError("Image has zero dynamic range")


def main() -> None:
    return None


if __name__ == "__main__":
    main()
