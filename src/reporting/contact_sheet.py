from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import pandas as pd
from PIL import Image, ImageOps

from src.config import DEFAULT_CONFIG_PATH, load_config, project_path
from src.logging_utils import configure_logging


def build_contact_sheet(image_paths: list[Path], columns: int, thumb_px: int) -> Image.Image:
    if not image_paths:
        raise ValueError("No images supplied for contact sheet.")
    rows = (len(image_paths) + columns - 1) // columns
    sheet = Image.new("RGB", (columns * thumb_px, rows * thumb_px), color="white")
    for index, image_path in enumerate(image_paths):
        image = Image.open(image_path).convert("RGB")
        image = ImageOps.contain(image, (thumb_px, thumb_px))
        x = (index % columns) * thumb_px
        y = (index // columns) * thumb_px
        sheet.paste(image, (x, y))
    return sheet


def contact_sheet_from_rankings(config: dict[str, Any], limit: int) -> Path:
    rankings = pd.read_parquet(project_path(config["inference"]["rankings_output"])).head(limit)
    if "png_path" not in rankings.columns:
        raise ValueError("Rankings must include a 'png_path' column.")
    image_paths = [project_path(path) for path in rankings["png_path"]]
    sheet = build_contact_sheet(
        image_paths,
        int(config["reporting"]["contact_sheet_columns"]),
        int(config["reporting"]["contact_sheet_thumb_px"]),
    )
    output_path = project_path(config["reporting"]["contact_sheet_output"])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output_path)
    return output_path


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Create a contact sheet for ranked candidates.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--limit", type=int, default=25)
    parser.add_argument("--log-level", default="INFO")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    configure_logging(args.log_level)
    config = load_config(args.config)
    output_path = contact_sheet_from_rankings(config, args.limit)
    print(f"Wrote contact sheet to {output_path}.")


if __name__ == "__main__":
    main()
