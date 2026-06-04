from __future__ import annotations

import argparse
import logging
import re
from pathlib import Path
from typing import Any

import pandas as pd
import yaml
from astropy.coordinates import Angle, SkyCoord
import astropy.units as u

from src.config import DEFAULT_CONFIG_PATH, load_config, project_path
from src.logging_utils import configure_logging


LOGGER = logging.getLogger(__name__)


def _clean_token(value: str) -> str:
    return value.strip().strip("*+‡odS")


def _skycoord_from_parts(ra_parts: list[str], dec_parts: list[str]) -> SkyCoord:
    ra = Angle(" ".join(ra_parts), unit=u.hourangle)
    dec = Angle(" ".join(dec_parts), unit=u.deg)
    return SkyCoord(ra=ra, dec=dec, frame="icrs")


def _looks_like_hms(tokens: list[str]) -> bool:
    if len(tokens) < 3:
        return False
    try:
        hour = int(tokens[0])
        minute = int(tokens[1])
        second = float(tokens[2])
    except ValueError:
        return False
    return 0 <= hour <= 23 and 0 <= minute <= 59 and 0.0 <= second < 60.0


def _coord_after(parts: list[str], start_index: int) -> SkyCoord | None:
    for index in range(start_index, max(start_index, len(parts) - 5)):
        if not _looks_like_hms(parts[index:index + 3]):
            continue
        dec_start = index + 3
        if len(parts) < dec_start + 3:
            continue
        dec_parts = parts[dec_start:dec_start + 3]
        try:
            return _skycoord_from_parts(parts[index:index + 3], dec_parts)
        except ValueError:
            continue
    return None


def _parse_misc2_line(line: str, source_file: str) -> dict[str, Any] | None:
    if not line or line.startswith("#"):
        return None
    parts = line.split()
    if len(parts) < 8 or not parts[0].startswith("J"):
        return None
    coord = _skycoord_from_parts(parts[1:4], parts[4:7])
    return {
        "source_name": parts[0],
        "label_family": "misc",
        "morphology": parts[7],
        "ra_deg": coord.ra.deg,
        "dec_deg": coord.dec.deg,
        "source_file": source_file,
    }


def _parse_named_hms_line(line: str, source_file: str, label_family: str) -> dict[str, Any] | None:
    parts = line.split()
    name_index = next((i for i, value in enumerate(parts) if value.startswith("ILTJ")), None)
    if name_index is None:
        return None
    source_name = _clean_token(parts[name_index])
    coord = _coord_after(parts, name_index + 1)
    if coord is None:
        return None
    return {
        "source_name": source_name,
        "label_family": label_family,
        "morphology": label_family,
        "ra_deg": coord.ra.deg,
        "dec_deg": coord.dec.deg,
        "source_file": source_file,
    }


def _parse_fixed_width_winged_line(line: str, source_file: str, label_family: str) -> dict[str, Any] | None:
    if not re.match(r"^\s*\d+", line):
        return None
    parts = line.split()
    if len(parts) < 8:
        return None
    coord = _coord_after(parts, 2)
    if coord is None:
        return None
    return {
        "source_name": parts[1],
        "label_family": label_family,
        "morphology": label_family,
        "ra_deg": coord.ra.deg,
        "dec_deg": coord.dec.deg,
        "source_file": source_file,
    }


def parse_label_file(path: Path) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    source_file = path.name
    label_family = path.stem
    for line in path.read_text(encoding="utf-8").splitlines():
        parser_result: dict[str, Any] | None
        if source_file == "misc2.txt":
            parser_result = _parse_misc2_line(line, source_file)
        elif source_file in {"wingedc.txt", "wingedt.txt"}:
            parser_result = _parse_fixed_width_winged_line(line, source_file, label_family)
        else:
            parser_result = _parse_named_hms_line(line, source_file, label_family)
        if parser_result is not None:
            rows.append(parser_result)
    return pd.DataFrame(rows)


def parse_allowed_labels(config: dict[str, Any]) -> pd.DataFrame:
    raw_labels_dir = project_path(config["paths"]["raw_labels_dir"])
    allowed_files = config["labels"]["allowed_files"]
    excluded = set(config["labels"]["excluded_files"])
    frames = []
    for filename in allowed_files:
        if filename in excluded:
            raise ValueError(f"Configured label file is excluded: {filename}")
        label_path = raw_labels_dir / filename
        LOGGER.info("Parsing label file %s", label_path)
        frames.append(parse_label_file(label_path))
    labels = pd.concat(frames, ignore_index=True)
    labels = labels.drop_duplicates(subset=["source_name", "source_file"]).reset_index(drop=True)
    return labels


def write_outputs(labels: pd.DataFrame, config: dict[str, Any]) -> None:
    output_path = project_path(config["labels"]["parsed_output"])
    report_path = project_path(config["labels"]["parsing_report"])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    labels.to_parquet(output_path, index=False)
    summary = {
        "rows": int(len(labels)),
        "files": labels.groupby("source_file").size().astype(int).to_dict(),
        "label_families": labels.groupby("label_family").size().astype(int).to_dict(),
    }
    report_path.write_text(yaml.safe_dump(summary, sort_keys=True), encoding="utf-8")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Parse rare radio morphology label files.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--log-level", default="INFO")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    configure_logging(args.log_level)
    config = load_config(args.config)
    labels = parse_allowed_labels(config)
    write_outputs(labels, config)
    print(f"Parsed {len(labels)} rare morphology labels.")


if __name__ == "__main__":
    main()
