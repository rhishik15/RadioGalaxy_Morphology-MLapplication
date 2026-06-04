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
    parse_file,
    to_float,
)


LOGGER = logging.getLogger(__name__)
SOURCE_FILE = "wingedt.txt"
SOURCE_KEY = "wingedt"


def _wing_subtype(line: str) -> str | None:
    subtype = line[111:114].strip()
    if subtype:
        return subtype
    tokens = line.split()
    for token in reversed(tokens):
        if token in {"XRG", "ZRG"}:
            return token
    return None


def parse_line(line: str, line_number: int) -> dict[str, Any] | None:
    if not re.match(r"^\s*\d+\s+J", line):
        return None
    source_name = line[4:14].strip()
    ra_raw = line[17:28].strip()
    dec_raw = f"{line[29:30]}{line[30:40]}".strip()
    coord = coord_from_raw(ra_raw, dec_raw)
    return make_row(
        source_name=source_name,
        ra_deg=coord.ra.deg,
        dec_deg=coord.dec.deg,
        ra_raw=ra_raw,
        dec_raw=dec_raw,
        source_file=SOURCE_FILE,
        family_label="WINGED_CONFIRMED",
        subtype_label=_wing_subtype(line),
        confidence_label="CONFIRMED",
        redshift=to_float(line[43:48]),
        flux_144=to_float(line[68:74]),
        rms=to_float(line[75:80]),
        angular_size_arcsec=to_float(line[92:95]),
        linear_size_kpc=to_float(line[96:100]),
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
    args = build_parser("Parse confirmed winged radio source labels.").parse_args()
    frame = run(args.config, args.log_level)
    print(f"Parsed {len(frame)} rows from {SOURCE_FILE}.")


if __name__ == "__main__":
    main()
