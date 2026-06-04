from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from PIL import Image

from src.config import ALLOWED_FAMILY_LABELS, project_path


def allowed_family_labels(config: dict | None = None) -> list[str]:
    if config is None:
        return ALLOWED_FAMILY_LABELS
    return list(config.get("labels", {}).get("allowed_family_labels", ALLOWED_FAMILY_LABELS))


def validate_coordinates(
    frame: pd.DataFrame,
    ra_column: str,
    dec_column: str,
    invalid_path: Path,
    context: str,
) -> pd.DataFrame:
    output = frame.copy()
    ra = pd.to_numeric(output[ra_column], errors="coerce")
    dec = pd.to_numeric(output[dec_column], errors="coerce")
    valid = np.isfinite(ra) & np.isfinite(dec) & (ra >= 0.0) & (ra < 360.0) & (dec >= -90.0) & (dec <= 90.0)
    invalid = output.loc[~valid].copy()
    invalid_path.parent.mkdir(parents=True, exist_ok=True)
    if not invalid.empty:
        invalid["coordinate_error"] = context
        invalid.to_csv(invalid_path, index=False)
    else:
        pd.DataFrame(columns=list(output.columns) + ["coordinate_error"]).to_csv(invalid_path, index=False)
    cleaned = output.loc[valid].copy()
    cleaned.loc[:, ra_column] = ra.loc[valid].to_numpy()
    cleaned.loc[:, dec_column] = dec.loc[valid].to_numpy()
    return cleaned.reset_index(drop=True)


def validate_image_file(path: Path, expected_size: int | None = None) -> tuple[bool, str | None, dict[str, object]]:
    diagnostics: dict[str, object] = {
        "exists": path.exists(),
        "width": None,
        "height": None,
        "dynamic_range": None,
    }
    if not path.exists():
        return False, "missing_file", diagnostics
    try:
        with Image.open(path) as image:
            image.verify()
        with Image.open(path) as image:
            diagnostics["width"], diagnostics["height"] = image.size
            if expected_size is not None and image.size != (expected_size, expected_size):
                return False, f"unexpected_dimensions:{image.size}", diagnostics
            data = np.asarray(image.convert("L"))
    except Exception as exc:
        return False, f"unreadable_image:{exc}", diagnostics
    dynamic_range = int(data.max()) - int(data.min()) if data.size else 0
    diagnostics["dynamic_range"] = dynamic_range
    if dynamic_range <= 0:
        return False, "zero_dynamic_range", diagnostics
    return True, None, diagnostics


def sha256_file(path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_summary(path: Path, rows: Iterable[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(list(rows)).to_csv(path, index=False)


def configured_path(config: dict, path_value: str) -> Path:
    return project_path(path_value)


def main() -> None:
    return None


if __name__ == "__main__":
    main()
