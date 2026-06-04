from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import pandas as pd
import yaml
from astropy.coordinates import SkyCoord
import astropy.units as u

from src.config import DEFAULT_CONFIG_PATH, load_config, project_path
from src.logging_utils import configure_logging


def build_matches(config: dict[str, Any]) -> pd.DataFrame:
    labels = pd.read_parquet(project_path(config["labels"]["parsed_output"]))
    catalog = pd.read_parquet(project_path(config["catalog"]["prepared_catalog"]))
    ra_col = config["catalog"]["ra_column"]
    dec_col = config["catalog"]["dec_column"]
    id_col = config["catalog"]["id_column"]
    label_coords = SkyCoord(labels["ra_deg"].to_numpy() * u.deg, labels["dec_deg"].to_numpy() * u.deg)
    catalog_coords = SkyCoord(catalog[ra_col].to_numpy() * u.deg, catalog[dec_col].to_numpy() * u.deg)
    idx, sep2d, _ = label_coords.match_to_catalog_sky(catalog_coords)
    max_sep = float(config["matching"]["radius_arcsec"]) * u.arcsec
    matched_mask = sep2d <= max_sep
    matched_catalog = catalog.iloc[idx[matched_mask]].reset_index(drop=True)
    matched_labels = labels.loc[matched_mask].reset_index(drop=True)
    result = matched_labels.copy()
    result["catalog_source_name"] = matched_catalog[id_col].to_numpy()
    result["catalog_ra_deg"] = matched_catalog[ra_col].to_numpy()
    result["catalog_dec_deg"] = matched_catalog[dec_col].to_numpy()
    result["match_sep_arcsec"] = sep2d[matched_mask].arcsec
    return result


def write_outputs(matches: pd.DataFrame, config: dict[str, Any]) -> Path:
    output_path = project_path(config["matching"]["output"])
    report_path = project_path(config["matching"]["report"])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    matches.to_parquet(output_path, index=False)
    summary = {
        "matches": int(len(matches)),
        "radius_arcsec": float(config["matching"]["radius_arcsec"]),
    }
    report_path.write_text(yaml.safe_dump(summary, sort_keys=True), encoding="utf-8")
    return output_path


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Cross-match parsed labels against a prepared catalog.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--log-level", default="INFO")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    configure_logging(args.log_level)
    config = load_config(args.config)
    matches = build_matches(config)
    output_path = write_outputs(matches, config)
    print(f"Wrote {len(matches)} matches to {output_path}.")


if __name__ == "__main__":
    main()
