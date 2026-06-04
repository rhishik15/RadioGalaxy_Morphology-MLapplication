from __future__ import annotations

import logging
import re
from typing import Any

from src.labels.common import (
    build_parser,
    clean_source_name,
    configure_cli,
    configured_bad_rows_path,
    configured_output_path,
    configured_source_path,
    find_coord_tokens,
    load_runtime_config,
    make_row,
    parse_file,
    to_float,
)


LOGGER = logging.getLogger(__name__)
SOURCE_FILE = "gddrg.txt"
SOURCE_KEY = "gddrg"


def parse_line(line: str, line_number: int) -> dict[str, Any] | None:
    if not re.match(r"^\s*\d+[A-Za-z*]?\s+ILTJ", line):
        return None
    tokens = line.split()
    name_index = next((i for i, token in enumerate(tokens) if token.startswith("ILTJ")), None)
    if name_index is None:
        raise ValueError("Missing ILTJ source name")
    coord_index, ra_raw, dec_raw, coord = find_coord_tokens(tokens, name_index + 1)
    tail = tokens[coord_index + 6:]
    redshift = to_float(tail[0]) if tail else None
    orientation = tail[-1] if tail and "-" in tail[-1] else None
    numeric_tail = [to_float(token) for token in tail[1:] if token != "+"]
    numeric_tail = [value for value in numeric_tail if value is not None]
    return make_row(
        source_name=clean_source_name(tokens[name_index]),
        ra_deg=coord.ra.deg,
        dec_deg=coord.dec.deg,
        ra_raw=ra_raw,
        dec_raw=dec_raw,
        source_file=SOURCE_FILE,
        family_label="GDDRG",
        subtype_label="GDDRG",
        confidence_label="KNOWN",
        redshift=redshift,
        flux_144=numeric_tail[2] if len(numeric_tail) > 2 else None,
        angular_size_arcsec=numeric_tail[0] if len(numeric_tail) > 0 else None,
        linear_size_kpc=numeric_tail[1] if len(numeric_tail) > 1 else None,
        orientation=orientation,
        raw_comment=line.strip(),
    )


def run(config_path, log_level: str):
    configure_cli(log_level)
    config = load_runtime_config(config_path)
    return parse_file(
        configured_source_path(config, SOURCE_KEY),
        configured_output_path(config, SOURCE_KEY),
        configured_bad_rows_path(config, SOURCE_KEY),
        parse_line,
        LOGGER,
    )


def main() -> None:
    args = build_parser("Parse GDDRG labels.").parse_args()
    frame = run(args.config, args.log_level)
    print(f"Parsed {len(frame)} rows from {SOURCE_FILE}.")


if __name__ == "__main__":
    main()
