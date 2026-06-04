from __future__ import annotations

import logging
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
)


LOGGER = logging.getLogger(__name__)
SOURCE_FILE = "misc2.txt"
SOURCE_KEY = "misc2"


def parse_line(line: str, line_number: int) -> dict[str, Any] | None:
    if line.lstrip().startswith("#"):
        return None
    tokens = line.split()
    if len(tokens) < 8 or not tokens[0].startswith("J"):
        return None
    ra_raw = " ".join(tokens[1:4])
    dec_raw = " ".join(tokens[4:7])
    coord = coord_from_raw(ra_raw, dec_raw)
    return make_row(
        source_name=tokens[0],
        ra_deg=coord.ra.deg,
        dec_deg=coord.dec.deg,
        ra_raw=ra_raw,
        dec_raw=dec_raw,
        source_file=SOURCE_FILE,
        family_label="MISC2_ORC",
        subtype_label=tokens[7],
        confidence_label="KNOWN",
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
    args = build_parser("Parse misc2 ORC labels.").parse_args()
    frame = run(args.config, args.log_level)
    print(f"Parsed {len(frame)} rows from {SOURCE_FILE}.")


if __name__ == "__main__":
    main()
