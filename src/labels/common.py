from __future__ import annotations

import argparse
import logging
import re
from pathlib import Path
from typing import Any, Callable

import pandas as pd
from astropy.coordinates import SkyCoord
import astropy.units as u

from src.config import DEFAULT_CONFIG_PATH, load_config, project_path
from src.logging_utils import configure_logging


OUTPUT_COLUMNS = [
    "source_name",
    "ra_deg",
    "dec_deg",
    "ra_raw",
    "dec_raw",
    "source_file",
    "family_label",
    "subtype_label",
    "confidence_label",
    "redshift",
    "flux_144",
    "rms",
    "angular_size_arcsec",
    "linear_size_kpc",
    "orientation",
    "raw_comment",
    "parse_status",
]

BAD_ROW_COLUMNS = ["line_number", "source_file", "raw_line", "error"]


def build_parser(description: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--log-level", default="INFO")
    return parser


def configure_cli(log_level: str) -> None:
    configure_logging(log_level)


def source_path(config: dict[str, Any], source_file: str) -> Path:
    return project_path(config["paths"]["raw_labels_dir"]) / source_file


def parsed_source_config(config: dict[str, Any], source_key: str) -> dict[str, Any]:
    return config["labels"]["parsed_sources"][source_key]


def configured_source_path(config: dict[str, Any], source_key: str) -> Path:
    return source_path(config, parsed_source_config(config, source_key)["source_file"])


def configured_output_path(config: dict[str, Any], source_key: str) -> Path:
    return project_path(parsed_source_config(config, source_key)["parsed_output"])


def configured_bad_rows_path(config: dict[str, Any], source_key: str) -> Path:
    return project_path(parsed_source_config(config, source_key)["bad_rows"])


def make_row(**values: Any) -> dict[str, Any]:
    row = {column: None for column in OUTPUT_COLUMNS}
    row.update(values)
    row["parse_status"] = row.get("parse_status") or "OK"
    return row


def to_float(value: str | None) -> float | None:
    if value is None:
        return None
    cleaned = value.strip().replace("−", "-").replace("–", "-")
    cleaned = cleaned.strip("*+,")
    if cleaned in {"", "-", "--", "—", "..."}:
        return None
    try:
        return float(cleaned)
    except ValueError:
        return None


def coord_from_raw(ra_raw: str, dec_raw: str) -> SkyCoord:
    return SkyCoord(ra=ra_raw, dec=dec_raw, unit=(u.hourangle, u.deg), frame="icrs")


def looks_like_hms(tokens: list[str]) -> bool:
    if len(tokens) < 3:
        return False
    try:
        hour = int(tokens[0])
        minute = int(tokens[1])
        second = float(tokens[2])
    except ValueError:
        return False
    return 0 <= hour <= 23 and 0 <= minute <= 59 and 0.0 <= second < 60.0


def find_coord_tokens(tokens: list[str], start_index: int) -> tuple[int, str, str, SkyCoord]:
    for index in range(start_index, max(start_index, len(tokens) - 5)):
        if not looks_like_hms(tokens[index:index + 3]):
            continue
        ra_raw = " ".join(tokens[index:index + 3])
        dec_raw = " ".join(tokens[index + 3:index + 6])
        try:
            coord = coord_from_raw(ra_raw, dec_raw)
        except ValueError:
            continue
        return index, ra_raw, dec_raw, coord
    raise ValueError("No valid RA/DEC token sequence found")


def clean_source_name(value: str) -> str:
    return value.strip().strip("*+‡odS")


def normalize_subtype(value: str | None) -> str | None:
    if value is None:
        return None
    cleaned = re.sub(r"[^A-Za-z0-9]+", "_", value.strip().upper()).strip("_")
    return cleaned or None


def write_results(
    rows: list[dict[str, Any]],
    bad_rows: list[dict[str, Any]],
    output_path: Path,
    bad_path: Path,
) -> pd.DataFrame:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    bad_path.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(rows, columns=OUTPUT_COLUMNS)
    frame.to_parquet(output_path, index=False)
    pd.DataFrame(bad_rows, columns=BAD_ROW_COLUMNS).to_csv(bad_path, index=False)
    return frame


def parse_file(
    input_path: Path,
    output_path: Path,
    bad_path: Path,
    parse_line: Callable[[str, int], dict[str, Any] | None],
    logger: logging.Logger,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    bad_rows: list[dict[str, Any]] = []
    for line_number, line in enumerate(input_path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            row = parse_line(line, line_number)
        except Exception as exc:
            logger.warning("Bad row in %s:%d: %s", input_path.name, line_number, exc)
            bad_rows.append(
                {
                    "line_number": line_number,
                    "source_file": input_path.name,
                    "raw_line": line,
                    "error": str(exc),
                }
            )
            continue
        if row is not None:
            rows.append(row)
    return write_results(rows, bad_rows, output_path, bad_path)


def load_runtime_config(config_path: Path) -> dict[str, Any]:
    return load_config(config_path)
