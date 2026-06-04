from __future__ import annotations

import logging
from typing import Any

from src.labels.common import (
    build_parser,
    clean_source_name,
    configure_cli,
    configured_bad_rows_path,
    configured_output_path,
    configured_source_path,
    load_runtime_config,
    make_row,
    parse_file,
    to_float,
)


LOGGER = logging.getLogger(__name__)
SOURCE_FILE = "final_table3_bt.txt"
SOURCE_KEY = "bent_tail"
FR_LABELS = {"FR-I", "FR-II", "FR-I/FR-II"}
TAIL_LABELS = {"NAT", "WAT"}


def parse_line(line: str, line_number: int) -> dict[str, Any] | None:
    tokens = line.split()
    if len(tokens) < 20 or not tokens[0].isdigit() or not tokens[1].startswith("ILTJ"):
        return None
    labels = [token.strip(",") for token in tokens if token.strip(",") in FR_LABELS | TAIL_LABELS]
    tail_label = next((label for label in labels if label in TAIL_LABELS), None)
    if tail_label is None:
        raise ValueError("Missing NAT/WAT bent-tail label")
    fr_label = next((label for label in labels if label in FR_LABELS), "UNKNOWN_FR")
    return make_row(
        source_name=clean_source_name(tokens[1]),
        ra_deg=to_float(tokens[2]),
        dec_deg=to_float(tokens[3]),
        ra_raw=tokens[2],
        dec_raw=tokens[3],
        source_file=SOURCE_FILE,
        family_label=tail_label,
        subtype_label=fr_label.replace("/", "_"),
        confidence_label="KNOWN",
        redshift=to_float(tokens[4]),
        flux_144=to_float(tokens[6]),
        rms=to_float(tokens[7]),
        angular_size_arcsec=to_float(tokens[13]),
        linear_size_kpc=to_float(tokens[14]),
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
    args = build_parser("Parse NAT/WAT bent-tail radio morphology labels.").parse_args()
    frame = run(args.config, args.log_level)
    print(f"Parsed {len(frame)} rows from {SOURCE_FILE}.")


if __name__ == "__main__":
    main()
