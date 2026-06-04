from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

import pandas as pd

from src.config import DEFAULT_CONFIG_PATH, load_config, project_path
from src.logging_utils import configure_logging


LOGGER = logging.getLogger(__name__)


def prepare_catalog(config: dict[str, Any]) -> pd.DataFrame:
    catalog_path = project_path(config["catalog"]["lotss_dr3_catalog"])
    if not catalog_path.exists():
        raise FileNotFoundError(f"Missing LoTSS DR3 catalog: {catalog_path}")
    LOGGER.info("Reading catalog %s", catalog_path)
    if catalog_path.suffix == ".parquet":
        catalog = pd.read_parquet(catalog_path)
    else:
        catalog = pd.read_csv(catalog_path)
    required = {
        config["catalog"]["id_column"],
        config["catalog"]["ra_column"],
        config["catalog"]["dec_column"],
    }
    missing = required.difference(catalog.columns)
    if missing:
        raise ValueError(f"Catalog missing required columns: {sorted(missing)}")
    return catalog


def write_catalog(catalog: pd.DataFrame, config: dict[str, Any]) -> Path:
    output_path = project_path(config["catalog"]["prepared_catalog"])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    catalog.to_parquet(output_path, index=False)
    return output_path


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Validate and prepare the LoTSS DR3 catalog.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--log-level", default="INFO")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    configure_logging(args.log_level)
    config = load_config(args.config)
    catalog = prepare_catalog(config)
    output_path = write_catalog(catalog, config)
    print(f"Wrote prepared catalog with {len(catalog)} rows to {output_path}.")


if __name__ == "__main__":
    main()
