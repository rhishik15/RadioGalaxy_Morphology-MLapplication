from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import pandas as pd

from src.config import DEFAULT_CONFIG_PATH, load_config, project_path
from src.logging_utils import configure_logging
from src.validation.common import validate_image_file


def research_product_checks(config: dict[str, Any], sample_size: int) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    manifest_path = project_path(config["training"]["rare_training_manifest"])
    rows.extend(_check_training_release_policy(manifest_path))
    rows.extend(_check_scored_and_review_outputs(config))
    rows.extend(_check_review_cutouts(config, sample_size))
    result = pd.DataFrame(rows)
    failed = result.loc[~result["ok"]]
    if not failed.empty:
        raise ValueError("Research product checks failed:\n" + failed.to_string(index=False))
    return result


def _check_training_release_policy(path: Path) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    if not path.exists():
        return [_row("training_manifest", "exists", False, str(path))]
    manifest = pd.read_parquet(path)
    rare = manifest.loc[~manifest["family_label"].eq("BACKGROUND")]
    background = manifest.loc[manifest["family_label"].eq("BACKGROUND")]
    rows.append(_row("training_manifest", "rare_rows_dr2", rare["image_release"].eq("DR2").all(), rare["image_release"].value_counts().to_dict()))
    rows.append(
        _row(
            "training_manifest",
            "background_rows_dr3",
            background["image_release"].eq("DR3").all(),
            background["image_release"].value_counts().to_dict(),
        )
    )
    rare_paths = rare["fits_path"].astype(str).str.contains("/dr2/")
    background_paths = background["fits_path"].astype(str).str.contains("/dr3/")
    rows.append(_row("training_manifest", "rare_paths_release_aware", bool(rare_paths.all()), f"bad={int((~rare_paths).sum())}"))
    rows.append(
        _row(
            "training_manifest",
            "background_paths_release_aware",
            bool(background_paths.all()),
            f"bad={int((~background_paths).sum())}",
        )
    )
    return rows


def _check_scored_and_review_outputs(config: dict[str, Any]) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    scored_path = project_path(config["inference"]["scored_candidates_output"])
    review_path = project_path(config["inference"]["rankings_output"])
    if not scored_path.exists():
        rows.append(_row("dr3_scored", "exists", False, str(scored_path)))
    else:
        scored = pd.read_parquet(scored_path)
        rows.append(_row("dr3_scored", "non_empty", not scored.empty, f"rows={len(scored)}"))
    if not review_path.exists():
        rows.append(_row("review_set", "exists", False, str(review_path)))
        return rows
    review = pd.read_parquet(review_path)
    total = int(config["inference"]["review_total"])
    minimum = int(config["inference"]["review_min_per_family"])
    maximum = int(config["inference"]["review_max_per_family"])
    counts = review["review_target_family"].value_counts()
    rows.append(_row("review_set", "row_count", len(review) == total, f"rows={len(review)} expected={total}"))
    rows.append(_row("review_set", "unique_source_id", not review["source_id"].duplicated().any(), f"duplicates={int(review['source_id'].duplicated().sum())}"))
    in_bounds = bool(((counts >= minimum) & (counts <= maximum)).all())
    rows.append(_row("review_set", "family_quota_bounds", in_bounds, counts.to_dict()))
    required_score = {"family_review_score", "target_family_probability", "review_target_family"}
    rows.append(_row("review_set", "weighted_review_columns", required_score.issubset(review.columns), sorted(required_score.difference(review.columns))))
    return rows


def _check_review_cutouts(config: dict[str, Any], sample_size: int) -> list[dict[str, object]]:
    manifest_path = project_path(config["inference"]["candidate_inspection_manifest"])
    rows: list[dict[str, object]] = []
    if not manifest_path.exists():
        return [_row("review_cutouts", "inspection_manifest_exists", False, str(manifest_path))]
    manifest = pd.read_csv(manifest_path)
    valid_status = manifest["render_status"].isin(["SUCCESS", "EXISTS"])
    rows.append(_row("review_cutouts", "all_rendered", bool(valid_status.all()), f"bad={int((~valid_status).sum())}"))
    sample = manifest.head(sample_size)
    invalid: list[dict[str, object]] = []
    for row in sample.itertuples(index=False):
        valid, error, _ = validate_image_file(Path(row.png_path), None)
        if not valid:
            invalid.append({"source_id": row.source_id, "error": error})
    rows.append(_row("review_cutouts", "sample_pngs_valid", not invalid, invalid))
    return rows


def _row(scope: str, check: str, ok: bool, detail: object) -> dict[str, object]:
    return {"scope": scope, "check": check, "ok": bool(ok), "detail": detail}


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Validate DR2-training / DR3-review research product artifacts.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--sample-size", type=int, default=50)
    parser.add_argument("--log-level", default="INFO")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    configure_logging(args.log_level)
    config = load_config(args.config)
    result = research_product_checks(config, args.sample_size)
    print(result.to_string(index=False))


if __name__ == "__main__":
    main()
