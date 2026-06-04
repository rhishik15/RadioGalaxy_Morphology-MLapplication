from __future__ import annotations

import logging
import re
from typing import Any

from src.labels.common import (
    build_parser,
    configure_cli,
    configured_bad_rows_path,
    configured_output_path,
    configured_source_path,
    coord_from_raw,
    load_runtime_config,
    make_row,
    normalize_subtype,
    parse_file,
    to_float,
)


LOGGER = logging.getLogger(__name__)
SOURCE_FILE = "wingedc.txt"
SOURCE_KEY = "wingedc"


def parse_line(line: str, line_number: int) -> dict[str, Any] | None:
    if not re.match(r"^\s*\d+\s+J", line):
        return None
    source_name = line[4:14].strip()
    ra_raw = line[17:28].strip()
    dec_raw = f"{line[29:30]}{line[30:40]}".strip()
    coord = coord_from_raw(ra_raw, dec_raw)
    raw_comment = line[94:146].strip()
    return make_row(
        source_name=source_name,
        ra_deg=coord.ra.deg,
        dec_deg=coord.dec.deg,
        ra_raw=ra_raw,
        dec_raw=dec_raw,
        source_file=SOURCE_FILE,
        family_label="WINGED_CANDIDATE",
        subtype_label=normalize_subtype(raw_comment),
        confidence_label="CANDIDATE",
        redshift=to_float(line[43:51]),
        flux_144=to_float(line[72:78]),
        rms=to_float(line[79:84]),
        angular_size_arcsec=to_float(line[85:88]),
        linear_size_kpc=to_float(line[89:93]),
        raw_comment=raw_comment,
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
    args = build_parser("Parse winged radio source candidate labels.").parse_args()
    frame = run(args.config, args.log_level)
    print(f"Parsed {len(frame)} rows from {SOURCE_FILE}.")


if __name__ == "__main__":
    main()
