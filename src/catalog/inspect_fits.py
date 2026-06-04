from __future__ import annotations

import argparse
import logging
from pathlib import Path

from astropy.io import fits

from src.config import DEFAULT_CONFIG_PATH, load_config, project_path
from src.logging_utils import configure_logging


LOGGER = logging.getLogger(__name__)


def inspect_fits_catalog(path: Path) -> dict[str, object]:
    if not path.exists():
        raise FileNotFoundError(f"Missing FITS catalog: {path}")
    with fits.open(path, memmap=True) as hdul:
        table_hdu = hdul[1]
        columns = [column.name for column in table_hdu.columns]
        row_count = len(table_hdu.data)
        dtypes = {name: str(table_hdu.data[name].dtype) for name in columns}
    return {"path": str(path), "rows": row_count, "columns": columns, "dtypes": dtypes}


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Inspect the LoTSS DR3 FITS source catalog.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--path", type=Path, default=None)
    parser.add_argument("--log-level", default="INFO")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    configure_logging(args.log_level)
    config = load_config(args.config)
    catalog_path = args.path or project_path(config["catalog"]["lotss_dr3_catalog"])
    summary = inspect_fits_catalog(catalog_path)
    print(f"FITS catalog: {summary['path']}")
    print(f"Rows: {summary['rows']}")
    print("Columns:")
    for column in summary["columns"]:
        print(f"  {column}: {summary['dtypes'][column]}")


if __name__ == "__main__":
    main()
