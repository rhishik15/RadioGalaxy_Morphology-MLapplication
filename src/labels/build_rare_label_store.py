from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd

from src.config import DEFAULT_CONFIG_PATH, project_path
from src.labels.common import OUTPUT_COLUMNS, configure_cli, configured_output_path, load_runtime_config
from src.labels import parse_bent_tail, parse_gddrg, parse_misc1, parse_misc2, parse_wingedc, parse_wingedt


LOGGER = logging.getLogger(__name__)
PARSER_MODULES = [
    ("misc1", parse_misc1),
    ("misc2", parse_misc2),
    ("gddrg", parse_gddrg),
    ("wingedc", parse_wingedc),
    ("wingedt", parse_wingedt),
    ("bent_tail", parse_bent_tail),
]


def build_store(config_path: Path, log_level: str, refresh: bool = True) -> pd.DataFrame:
    configure_cli(log_level)
    config = load_runtime_config(config_path)
    frames = []
    for name, module in PARSER_MODULES:
        parsed_path = configured_output_path(config, name)
        if refresh or not parsed_path.exists():
            LOGGER.info("Running parser for %s", name)
            frame = module.run(config_path, log_level)
        else:
            LOGGER.info("Reading existing parsed file %s", parsed_path)
            frame = pd.read_parquet(parsed_path)
        frames.append(frame)
    store = pd.concat(frames, ignore_index=True)
    store = store[OUTPUT_COLUMNS]
    output_path = project_path(config["labels"]["rare_label_store"])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    store.to_parquet(output_path, index=False)
    counts = (
        store.groupby(["family_label", "subtype_label", "confidence_label"], dropna=False)
        .size()
        .reset_index(name="count")
        .sort_values(["family_label", "subtype_label", "confidence_label"])
    )
    counts_path = project_path(config["labels"]["rare_label_counts"])
    counts_path.parent.mkdir(parents=True, exist_ok=True)
    counts.to_csv(counts_path, index=False)
    return store


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build the combined rare label store.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--log-level", default="INFO")
    parser.add_argument("--no-refresh", action="store_true", help="Reuse existing parsed parquet files when present.")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    store = build_store(args.config, args.log_level, refresh=not args.no_refresh)
    print(f"Wrote rare label store with {len(store)} rows.")


if __name__ == "__main__":
    main()
