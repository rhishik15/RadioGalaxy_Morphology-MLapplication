from __future__ import annotations

import importlib.metadata
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from src.validation.common import sha256_file


PACKAGES = ["numpy", "pandas", "scikit-learn", "xgboost", "pyarrow", "pillow", "astropy"]


def metadata_path_for(model_path: Path) -> Path:
    return model_path.with_suffix(model_path.suffix + ".metadata.json")


def package_versions() -> dict[str, str | None]:
    versions: dict[str, str | None] = {}
    for package in PACKAGES:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    return versions


def write_model_metadata(
    model_path: Path,
    *,
    model_type: str,
    training_manifest_path: Path,
    feature_columns: list[str],
    label_set: list[str],
    random_state: int,
    n_train: int,
    n_validation: int,
    metrics_summary: dict[str, Any],
) -> None:
    metadata = {
        "model_type": model_type,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "training_manifest_path": str(training_manifest_path),
        "training_manifest_sha256": sha256_file(training_manifest_path) if training_manifest_path.exists() else None,
        "model_sha256": sha256_file(model_path),
        "feature_columns": feature_columns,
        "label_set": label_set,
        "python_version": sys.version,
        "platform": platform.platform(),
        "package_versions": package_versions(),
        "random_state": random_state,
        "n_train": int(n_train),
        "n_validation": int(n_validation),
        "metrics_summary": _json_safe(metrics_summary),
    }
    path = metadata_path_for(model_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8")


def load_model_metadata(model_path: Path) -> dict[str, Any]:
    path = metadata_path_for(model_path)
    if not path.exists():
        raise FileNotFoundError(f"Missing model metadata JSON next to artifact: {path}")
    metadata = json.loads(path.read_text(encoding="utf-8"))
    required = {"model_type", "feature_columns", "label_set", "model_sha256"}
    missing = required.difference(metadata)
    if missing:
        raise ValueError(f"Model metadata missing required keys for {model_path}: {sorted(missing)}")
    expected_hash = metadata.get("model_sha256")
    if expected_hash and sha256_file(model_path) != expected_hash:
        raise ValueError(f"Model artifact hash mismatch: {model_path}")
    return metadata


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_safe(item) for item in value]
    if isinstance(value, tuple):
        return [_json_safe(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value


def main() -> None:
    return None


if __name__ == "__main__":
    main()
