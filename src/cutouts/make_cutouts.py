from __future__ import annotations

import argparse
import logging
from pathlib import Path

from src.config import DEFAULT_CONFIG_PATH, load_config, project_path
from src.logging_utils import configure_logging


LOGGER = logging.getLogger(__name__)


def ensure_cutout_dirs(config: dict) -> tuple[Path, Path]:
    fits_dir = project_path(config["paths"]["fits_cutouts_dir"])
    png_dir = project_path(config["paths"]["png_cutouts_dir"])
    fits_dir.mkdir(parents=True, exist_ok=True)
    png_dir.mkdir(parents=True, exist_ok=True)
    LOGGER.info("Cutout directories ready: %s, %s", fits_dir, png_dir)
    return fits_dir, png_dir


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Prepare cutout output directories.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--log-level", default="INFO")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    configure_logging(args.log_level)
    config = load_config(args.config)
    fits_dir, png_dir = ensure_cutout_dirs(config)
    print(f"Cutout directories ready: {fits_dir} and {png_dir}.")


if __name__ == "__main__":
    main()
