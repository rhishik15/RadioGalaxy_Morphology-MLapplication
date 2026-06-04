from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

import pandas as pd
from astropy.io import fits

from src.catalog.features import (
    REQUIRED_COLUMNS,
    add_candidate_features,
    feature_quality_summary,
    filter_candidates,
    fits_chunk_to_frame,
    required_columns_present,
)
from src.config import DEFAULT_CONFIG_PATH, load_config, project_path
from src.logging_utils import configure_logging


LOGGER = logging.getLogger(__name__)


def iter_chunk_bounds(total_rows: int, chunk_size: int, max_rows: int | None) -> list[tuple[int, int]]:
    row_limit = total_rows if max_rows is None else min(total_rows, max_rows)
    return [(start, min(start + chunk_size, row_limit)) for start in range(0, row_limit, chunk_size)]


def build_candidate_summary(total_rows: int, processed_rows: int, retained_rows: int) -> pd.DataFrame:
    retention_pct = 0.0 if processed_rows == 0 else retained_rows / processed_rows * 100.0
    return pd.DataFrame(
        [
            {
                "total_catalog_rows": total_rows,
                "rows_processed": processed_rows,
                "rows_retained": retained_rows,
                "retention_percentage": retention_pct,
            }
        ]
    )


def build_candidates(config: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    catalog_path = project_path(config["catalog"]["lotss_dr3_catalog"])
    output_path = project_path(config["catalog"]["dr3_candidates"])
    summary_path = project_path(config["catalog"]["dr3_candidate_summary"])
    feature_summary_path = project_path(config["catalog"].get("feature_quality_summary", "reports/catalog/feature_quality_summary.csv"))
    filters = config["catalog_filters"]
    chunk_size = int(config["catalog"].get("chunk_size", filters["chunk_size"]))
    max_rows = config["catalog"].get("max_rows", filters.get("max_rows"))
    max_rows = None if max_rows is None else int(max_rows)
    if not catalog_path.exists():
        raise FileNotFoundError(f"Missing LoTSS DR3 FITS catalog: {catalog_path}")
    if chunk_size <= 0:
        raise ValueError("catalog.chunk_size must be a positive integer")
    if max_rows is not None and max_rows <= 0:
        raise ValueError("catalog.max_rows must be null or a positive integer")
    candidate_chunks: list[pd.DataFrame] = []
    feature_summaries: list[pd.DataFrame] = []
    with fits.open(catalog_path, memmap=True) as hdul:
        if len(hdul) <= 1:
            raise ValueError(f"FITS catalog must contain HDU 1 table data: {catalog_path}")
        if hdul[1].data is None:
            raise ValueError(f"FITS catalog HDU 1 has no table data: {catalog_path}")
        table = hdul[1].data
        if not getattr(table, "names", None):
            raise ValueError(f"FITS catalog HDU 1 has no named columns: {catalog_path}")
        available_columns = list(table.names)
        missing = required_columns_present(available_columns)
        if missing:
            raise ValueError(f"FITS catalog missing required columns: {sorted(missing)}")
        total_rows = len(table)
        processed_rows = 0
        retained_rows = 0
        for start, stop in iter_chunk_bounds(total_rows, chunk_size, max_rows):
            LOGGER.info("Processing FITS rows %d:%d", start, stop)
            frame = fits_chunk_to_frame(table, start, stop, REQUIRED_COLUMNS)
            featured = add_candidate_features(frame)
            feature_summaries.append(feature_quality_summary(featured).assign(chunk_start=start, chunk_stop=stop))
            candidates = filter_candidates(featured, filters)
            processed_rows += stop - start
            retained_rows += len(candidates)
            if not candidates.empty:
                candidate_chunks.append(candidates)
    if candidate_chunks:
        candidate_frame = pd.concat(candidate_chunks, ignore_index=True)
    else:
        from src.catalog.features import CANDIDATE_OUTPUT_COLUMNS

        candidate_frame = pd.DataFrame(columns=CANDIDATE_OUTPUT_COLUMNS)
    summary = build_candidate_summary(total_rows, processed_rows, retained_rows)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    feature_summary_path.parent.mkdir(parents=True, exist_ok=True)
    candidate_frame.to_parquet(output_path, index=False)
    summary.to_csv(summary_path, index=False)
    if feature_summaries:
        feature_summary = pd.concat(feature_summaries, ignore_index=True)
        feature_summary.groupby("reason", as_index=False)["count"].sum().sort_values("reason").to_csv(feature_summary_path, index=False)
    else:
        pd.DataFrame(columns=["reason", "count"]).to_csv(feature_summary_path, index=False)
    retention = float(summary.loc[0, "retention_percentage"])
    LOGGER.info(
        "Processed %d of %d rows; retained %d candidates (%.4f%%).",
        processed_rows,
        total_rows,
        retained_rows,
        retention,
    )
    return candidate_frame, summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build LoTSS DR3 morphology candidate catalog.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--log-level", default="INFO")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    configure_logging(args.log_level)
    config = load_config(args.config)
    candidates, summary = build_candidates(config)
    retention = float(summary.loc[0, "retention_percentage"])
    print(f"Wrote {len(candidates)} DR3 candidates ({retention:.4f}% retained).")


if __name__ == "__main__":
    main()
