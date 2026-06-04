from __future__ import annotations

from pathlib import Path
import string
from typing import Any

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "config.yaml"
ALLOWED_FAMILY_LABELS = [
    "MISC1",
    "MISC2_ORC",
    "GDDRG",
    "WINGED_CANDIDATE",
    "WINGED_CONFIRMED",
    "NAT",
    "WAT",
    "BACKGROUND",
]
RARE_FAMILY_LABELS = [label for label in ALLOWED_FAMILY_LABELS if label != "BACKGROUND"]
ALLOWED_STRETCHES = {"linear", "sqrt", "log", "asinh"}
ALLOWED_RANKING_MODES = {"top_total", "rare_family_per_class", "weighted_family_review"}
ALLOWED_FAMILY_SCORE_RULES = {"p_rare_x_p_family"}
REQUIRED_SECTIONS = [
    "paths",
    "label_files",
    "labels",
    "catalog",
    "catalog_filters",
    "matching",
    "background",
    "cutouts",
    "training",
    "inference",
]
REQUIRED_CUTOUT_KEYS = [
    "download_url_template",
    "scale_arcmin",
    "min_scale_arcmin",
    "max_scale_arcmin",
    "image_size_model",
    "image_size_hd",
    "image_size_preview",
    "percentile_vmin",
    "percentile_vmax",
    "stretch",
    "download_timeout_seconds",
    "fits_dir",
    "png_model_dir",
    "png_hd_dir",
    "png_preview_dir",
]


def load_config(config_path: Path = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    with config_path.open("r", encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    if not isinstance(config, dict):
        raise ValueError(f"Config did not parse to a mapping: {config_path}")
    _normalize_config(config)
    validate_config(config)
    ensure_configured_directories(config)
    return config


def project_path(path_value: str | Path) -> Path:
    path = Path(path_value)
    if path.is_absolute():
        return path
    return PROJECT_ROOT / path


def _normalize_config(config: dict[str, Any]) -> None:
    if "label_files" not in config and "labels" in config:
        labels = config["labels"]
        config["label_files"] = {
            "allowed_files": labels.get("allowed_files", []),
            "excluded_files": labels.get("excluded_files", []),
        }
    training = config.get("training", {})
    if "test_size" not in training and "test_fraction" in training:
        training["test_size"] = training["test_fraction"]
    if "test_fraction" not in training and "test_size" in training:
        training["test_fraction"] = training["test_size"]
    catalog = config.get("catalog", {})
    filters = config.get("catalog_filters", {})
    if "chunk_size" not in catalog and "chunk_size" in filters:
        catalog["chunk_size"] = filters["chunk_size"]
    if "max_rows" not in catalog and "max_rows" in filters:
        catalog["max_rows"] = filters["max_rows"]
    inference = config.get("inference", {})
    inference.setdefault("ranking_mode", "weighted_family_review")
    inference.setdefault("review_total", 1000)
    inference.setdefault("review_min_per_family", 100)
    inference.setdefault("review_max_per_family", 300)
    inference.setdefault("review_families", RARE_FAMILY_LABELS)
    inference.setdefault("family_score_rule", "p_rare_x_p_family")


def validate_config(config: dict[str, Any]) -> None:
    _require_sections(config)
    _validate_label_config(config)
    _validate_cutouts(config["cutouts"])
    _validate_catalog(config)
    _validate_matching(config["matching"])
    _validate_background(config["background"])
    _validate_training(config["training"])
    _validate_inference(config["inference"])


def ensure_configured_directories(config: dict[str, Any]) -> None:
    for section in ("paths",):
        for value in config.get(section, {}).values():
            if isinstance(value, str):
                project_path(value).mkdir(parents=True, exist_ok=True)
    for section_name in ("labels", "catalog", "matching", "background", "cutouts", "training", "inference", "reporting"):
        section = config.get(section_name, {})
        if not isinstance(section, dict):
            continue
        for key, value in section.items():
            if isinstance(value, str) and _looks_like_output_path(key, value):
                project_path(value).parent.mkdir(parents=True, exist_ok=True)


def _require_sections(config: dict[str, Any]) -> None:
    missing = [section for section in REQUIRED_SECTIONS if section not in config]
    if missing:
        raise ValueError(f"Config missing required sections: {missing}")
    for section in REQUIRED_SECTIONS:
        if not isinstance(config[section], dict):
            raise ValueError(f"Config section must be a mapping: {section}")


def _validate_label_config(config: dict[str, Any]) -> None:
    labels = config["labels"]
    configured = labels.get("allowed_family_labels", ALLOWED_FAMILY_LABELS)
    if list(configured) != ALLOWED_FAMILY_LABELS:
        raise ValueError(f"labels.allowed_family_labels must exactly match {ALLOWED_FAMILY_LABELS}")
    forbidden = {"FRI", "FRII", "HYBRID"}
    allowed_files = set(config["label_files"].get("allowed_files", []))
    excluded = set(config["label_files"].get("excluded_files", []))
    if forbidden.intersection(allowed_files):
        raise ValueError("label_files.allowed_files must not include FRI, FRII, or HYBRID")
    if not forbidden.issubset(excluded):
        raise ValueError("label_files.excluded_files must include FRI, FRII, and HYBRID")


def _validate_cutouts(cutouts: dict[str, Any]) -> None:
    missing = [key for key in REQUIRED_CUTOUT_KEYS if key not in cutouts]
    if missing:
        raise ValueError(f"Config cutouts missing required keys: {missing}")
    template = str(cutouts["download_url_template"]).strip()
    if not template:
        raise ValueError("cutouts.download_url_template must be non-empty")
    placeholders = {field_name for _, field_name, _, _ in string.Formatter().parse(template) if field_name}
    required = {"ra_deg", "dec_deg"}
    if not required.issubset(placeholders):
        raise ValueError("cutouts.download_url_template must include {ra_deg} and {dec_deg}")
    if not ({"scale_arcmin", "size_arcmin"} & placeholders):
        raise ValueError("cutouts.download_url_template must include {scale_arcmin} or {size_arcmin}")
    scale = _positive_float(cutouts, "scale_arcmin", "cutouts")
    min_scale = _positive_float(cutouts, "min_scale_arcmin", "cutouts")
    max_scale = _positive_float(cutouts, "max_scale_arcmin", "cutouts")
    if not min_scale <= scale <= max_scale:
        raise ValueError("cutouts scale must satisfy min_scale_arcmin <= scale_arcmin <= max_scale_arcmin")
    for key in ("image_size_model", "image_size_hd", "image_size_preview", "download_timeout_seconds"):
        _positive_int(cutouts, key, "cutouts")
    vmin = _float(cutouts, "percentile_vmin", "cutouts")
    vmax = _float(cutouts, "percentile_vmax", "cutouts")
    if not 0.0 <= vmin <= 100.0 or not 0.0 <= vmax <= 100.0 or vmin >= vmax:
        raise ValueError("cutouts percentiles must satisfy 0 <= percentile_vmin < percentile_vmax <= 100")
    stretch = str(cutouts["stretch"]).lower()
    if stretch not in ALLOWED_STRETCHES:
        raise ValueError(f"cutouts.stretch must be one of {sorted(ALLOWED_STRETCHES)}")
    if "max_download_bytes" in cutouts and cutouts["max_download_bytes"] is not None:
        _positive_int(cutouts, "max_download_bytes", "cutouts")


def _validate_catalog(config: dict[str, Any]) -> None:
    catalog = config["catalog"]
    filters = config["catalog_filters"]
    chunk_size = catalog.get("chunk_size", filters.get("chunk_size"))
    max_rows = catalog.get("max_rows", filters.get("max_rows"))
    _validate_positive_int_value(chunk_size, "catalog.chunk_size")
    if max_rows is not None:
        _validate_positive_int_value(max_rows, "catalog.max_rows")


def _validate_matching(matching: dict[str, Any]) -> None:
    _positive_float(matching, "radius_arcsec", "matching")


def _validate_background(background: dict[str, Any]) -> None:
    _positive_float(background, "exclude_radius_arcsec", "background")
    if "max_background" in background:
        _positive_int(background, "max_background", "background")
    if "quantile_bins" in background:
        _positive_int(background, "quantile_bins", "background")


def _validate_training(training: dict[str, Any]) -> None:
    test_size = _float(training, "test_size", "training")
    if not 0.0 < test_size < 1.0:
        raise ValueError("training.test_size must be between 0 and 1")


def _validate_inference(inference: dict[str, Any]) -> None:
    for key, value in inference.items():
        if "threshold" in key and value is not None:
            numeric = float(value)
            if not 0.0 <= numeric <= 1.0:
                raise ValueError(f"inference.{key} must be between 0 and 1")
    if "top_k_per_family" in inference:
        _positive_int(inference, "top_k_per_family", "inference")
    mode = str(inference.get("ranking_mode", "weighted_family_review")).lower()
    if mode not in ALLOWED_RANKING_MODES:
        raise ValueError(f"inference.ranking_mode must be one of {sorted(ALLOWED_RANKING_MODES)}")
    score_rule = str(inference.get("family_score_rule", "p_rare_x_p_family")).lower()
    if score_rule not in ALLOWED_FAMILY_SCORE_RULES:
        raise ValueError(f"inference.family_score_rule must be one of {sorted(ALLOWED_FAMILY_SCORE_RULES)}")
    review_total = _positive_int(inference, "review_total", "inference")
    min_per_family = _positive_int(inference, "review_min_per_family", "inference")
    max_per_family = _positive_int(inference, "review_max_per_family", "inference")
    if min_per_family > max_per_family:
        raise ValueError("inference.review_min_per_family must be <= inference.review_max_per_family")
    families = list(inference.get("review_families", RARE_FAMILY_LABELS))
    if not families:
        raise ValueError("inference.review_families must not be empty")
    invalid = sorted(set(families).difference(RARE_FAMILY_LABELS))
    if invalid:
        raise ValueError(f"inference.review_families must be rare labels only, got {invalid}")
    if len(set(families)) != len(families):
        raise ValueError("inference.review_families must not contain duplicates")
    if review_total < min_per_family * len(families):
        raise ValueError("inference.review_total is smaller than review_min_per_family * review_families")
    if review_total > max_per_family * len(families):
        raise ValueError("inference.review_total is larger than review_max_per_family * review_families")


def _looks_like_output_path(key: str, value: str) -> bool:
    suffix = Path(value).suffix.lower()
    output_key = any(token in key for token in ("output", "report", "summary", "manifest", "model", "path", "csv", "parquet", "matrix", "rankings"))
    return output_key or suffix in {".csv", ".parquet", ".json", ".yaml", ".yml", ".png", ".pkl"}


def _float(section: dict[str, Any], key: str, section_name: str) -> float:
    try:
        return float(section[key])
    except KeyError as exc:
        raise ValueError(f"{section_name}.{key} is required") from exc
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{section_name}.{key} must be numeric") from exc


def _positive_float(section: dict[str, Any], key: str, section_name: str) -> float:
    value = _float(section, key, section_name)
    if value <= 0.0:
        raise ValueError(f"{section_name}.{key} must be positive")
    return value


def _positive_int(section: dict[str, Any], key: str, section_name: str) -> int:
    try:
        value = section[key]
    except KeyError as exc:
        raise ValueError(f"{section_name}.{key} is required") from exc
    return _validate_positive_int_value(value, f"{section_name}.{key}")


def _validate_positive_int_value(value: Any, name: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a positive integer")
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a positive integer") from exc
    if parsed <= 0 or float(value) != parsed:
        raise ValueError(f"{name} must be a positive integer")
    return parsed
