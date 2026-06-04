from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import pandas as pd

from src.config import DEFAULT_CONFIG_PATH, RARE_FAMILY_LABELS, load_config, project_path
from src.logging_utils import configure_logging


ALLOWED_REVIEW_STATUS = {"ACCEPT", "REJECT", "UNCERTAIN"}


def ingest_review(config: dict[str, Any], input_path: Path | None = None) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    review_path = input_path or project_path(config["inference"]["review_input_csv"])
    if not review_path.exists():
        raise FileNotFoundError(f"Missing completed human review CSV: {review_path}")
    review = pd.read_csv(review_path)
    required = {"source_id", "source_name", "ra_deg", "dec_deg", "review_status", "verified_family"}
    missing = sorted(required.difference(review.columns))
    if missing:
        raise ValueError(f"Human review CSV missing required columns: {missing}")
    review = review.copy()
    review["review_status"] = review["review_status"].fillna("").astype(str).str.strip().str.upper()
    invalid_status = review["review_status"].ne("") & ~review["review_status"].isin(ALLOWED_REVIEW_STATUS)
    if invalid_status.any():
        bad = sorted(review.loc[invalid_status, "review_status"].unique())
        raise ValueError(f"Invalid review_status values: {bad}")

    accepted = _accepted_rows(review.loc[review["review_status"].eq("ACCEPT")])
    rejected = _rejected_rows(review.loc[review["review_status"].eq("REJECT")])
    uncertain = review.loc[review["review_status"].eq("UNCERTAIN")].copy()
    pending = review.loc[review["review_status"].eq("")].copy()
    summary = pd.DataFrame(
        [
            {"metric": "input_rows", "value": len(review)},
            {"metric": "accepted_rows", "value": len(accepted)},
            {"metric": "rejected_rows", "value": len(rejected)},
            {"metric": "uncertain_rows", "value": len(uncertain)},
            {"metric": "pending_rows", "value": len(pending)},
        ]
    )
    return accepted, rejected, uncertain, summary


def _accepted_rows(frame: pd.DataFrame) -> pd.DataFrame:
    output = frame.copy()
    verified = output["verified_family"].fillna("").astype(str).str.strip()
    fallback = output.get("review_target_family", pd.Series("", index=output.index)).fillna("").astype(str).str.strip()
    output["family_label"] = verified.where(verified.ne(""), fallback)
    invalid_family = ~output["family_label"].isin(RARE_FAMILY_LABELS)
    if invalid_family.any():
        bad = output.loc[invalid_family, ["source_id", "family_label"]]
        raise ValueError("Accepted rows must have a rare verified_family:\n" + bad.to_string(index=False))
    output["subtype_label"] = "HUMAN_VERIFIED_DR3"
    output["confidence_label"] = "CONFIRMED"
    output["source_file"] = "human_review"
    output["image_release"] = "DR3"
    output["is_background"] = False
    return output.reset_index(drop=True)


def _rejected_rows(frame: pd.DataFrame) -> pd.DataFrame:
    output = frame.copy()
    output["family_label"] = "BACKGROUND"
    output["subtype_label"] = "HARD_NEGATIVE_DR3"
    output["confidence_label"] = "NEGATIVE"
    output["source_file"] = "human_review"
    output["image_release"] = "DR3"
    output["is_background"] = True
    return output.reset_index(drop=True)


def write_outputs(
    accepted: pd.DataFrame,
    rejected: pd.DataFrame,
    uncertain: pd.DataFrame,
    summary: pd.DataFrame,
    config: dict[str, Any],
) -> None:
    outputs = {
        "accepted": project_path(config["inference"]["review_ingested_rare_output"]),
        "rejected": project_path(config["inference"]["review_hard_background_output"]),
        "uncertain": project_path(config["inference"]["review_uncertain_output"]),
        "summary": project_path(config["inference"]["review_ingestion_summary"]),
    }
    for path in outputs.values():
        path.parent.mkdir(parents=True, exist_ok=True)
    accepted.to_parquet(outputs["accepted"], index=False)
    rejected.to_parquet(outputs["rejected"], index=False)
    uncertain.to_csv(outputs["uncertain"], index=False)
    summary.to_csv(outputs["summary"], index=False)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Ingest human review labels for weighted DR3 rare-morphology candidates.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--input", type=Path, default=None, help="Completed human review CSV. Defaults to config path.")
    parser.add_argument("--log-level", default="INFO")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    configure_logging(args.log_level)
    config = load_config(args.config)
    accepted, rejected, uncertain, summary = ingest_review(config, args.input)
    write_outputs(accepted, rejected, uncertain, summary, config)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
