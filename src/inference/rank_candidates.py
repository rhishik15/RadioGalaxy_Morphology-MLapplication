from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import DEFAULT_CONFIG_PATH, load_config, project_path
from src.logging_utils import configure_logging

RARE_FAMILIES = ["MISC1", "MISC2_ORC", "GDDRG", "WINGED_CANDIDATE", "WINGED_CONFIRMED", "NAT", "WAT"]


def rank_candidates(config: dict[str, Any]) -> pd.DataFrame:
    scored_path = project_path(config["inference"].get("scored_candidates_output", config["inference"]["rankings_output"]))
    if not scored_path.exists():
        scored_path = project_path(config["inference"]["rankings_output"])
    scored = pd.read_parquet(scored_path)
    mode = str(config["inference"].get("ranking_mode", "rare_family_per_class")).lower()
    if mode == "top_total":
        return _rank_top_total(scored, config)
    if mode == "rare_family_per_class":
        return _rank_rare_family_per_class(scored, config)
    if mode == "weighted_family_review":
        return _rank_weighted_family_review(scored, config)
    raise ValueError(f"Unsupported inference.ranking_mode: {mode}")


def _rank_top_total(scored: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    ranked = _sort_rankings(scored)
    top_k = int(config["inference"].get("top_k_total", 1000))
    return ranked.head(top_k).reset_index(drop=True)


def _rank_rare_family_per_class(scored: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    if not bool(config["inference"].get("include_background_in_rankings", False)):
        scored = scored.loc[~scored["predicted_family"].eq("BACKGROUND")].copy()
    ranked = _sort_rankings(scored)
    top_k = int(config["inference"].get("top_k_per_family", 100))
    return (
        ranked.groupby("predicted_family", group_keys=False, dropna=False)
        .head(top_k)
        .sort_values(
            ["inspection_priority", "p_rare", "confidence", "p_BACKGROUND"],
            ascending=[False, False, False, True],
        )
        .reset_index(drop=True)
    )


def _sort_rankings(scored: pd.DataFrame) -> pd.DataFrame:
    return scored.sort_values(
        ["p_rare", "inspection_priority", "p_BACKGROUND", "confidence"],
        ascending=[False, False, True, False],
    ).reset_index(drop=True)


def _rank_weighted_family_review(scored: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    families = list(config["inference"].get("review_families", RARE_FAMILIES))
    required = {"source_id", "p_rare", "p_BACKGROUND", *[f"p_{family}" for family in families]}
    missing = sorted(required.difference(scored.columns))
    if missing:
        raise ValueError(f"Scored candidates missing required weighted-review columns: {missing}")
    quotas, quota_summary = _review_quotas(config, families)
    long_rows: list[pd.DataFrame] = []
    for family in families:
        family_frame = scored.copy()
        family_frame["review_target_family"] = family
        family_frame["target_family_probability"] = pd.to_numeric(family_frame[f"p_{family}"], errors="coerce")
        family_frame["family_review_score"] = pd.to_numeric(family_frame["p_rare"], errors="coerce") * family_frame[
            "target_family_probability"
        ]
        family_frame = family_frame.replace([np.inf, -np.inf], np.nan)
        family_frame = family_frame.dropna(subset=["source_id", "family_review_score", "p_rare", "target_family_probability"])
        long_rows.append(family_frame)
    long = pd.concat(long_rows, ignore_index=True)
    long = long.sort_values(
        ["source_id", "family_review_score", "p_rare", "target_family_probability", "p_BACKGROUND"],
        ascending=[True, False, False, False, True],
    )
    best_family = long.drop_duplicates("source_id", keep="first")[["source_id", "review_target_family"]].rename(
        columns={"review_target_family": "_best_review_family"}
    )
    long = long.merge(best_family, on="source_id", how="left")

    selected_by_family: dict[str, pd.DataFrame] = {}
    used_source_ids: set[str] = set()
    for family in families:
        quota = quotas[family]
        pool = _sorted_family_pool(long.loc[long["review_target_family"].eq(family)])
        primary = pool.loc[pool["_best_review_family"].eq(family)]
        selected_by_family[family] = _take_unused(primary, quota, used_source_ids)

    selected: list[pd.DataFrame] = []
    for family in families:
        quota = quotas[family]
        pool = _sorted_family_pool(long.loc[long["review_target_family"].eq(family)])
        chosen = selected_by_family[family]
        if len(chosen) < quota:
            backfill = _take_unused(pool, quota - len(chosen), used_source_ids)
            chosen = pd.concat([chosen, backfill], ignore_index=True)
        if len(chosen) < quota:
            raise ValueError(f"Could only select {len(chosen)} review candidates for {family}; quota is {quota}")
        chosen = chosen.head(quota).copy()
        chosen["review_family_rank"] = range(1, len(chosen) + 1)
        chosen["review_family_quota"] = quota
        selected.append(chosen)
    ranked = pd.concat(selected, ignore_index=True)
    ranked = ranked.sort_values(
        ["review_target_family", "review_family_rank", "family_review_score"],
        ascending=[True, True, False],
    ).reset_index(drop=True)
    _write_review_summary(quota_summary, ranked, config)
    return ranked.drop(columns=["_best_review_family"], errors="ignore")


def _sorted_family_pool(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.sort_values(
        ["family_review_score", "p_rare", "target_family_probability", "p_BACKGROUND"],
        ascending=[False, False, False, True],
    ).reset_index(drop=True)


def _take_unused(frame: pd.DataFrame, count: int, used_source_ids: set[str]) -> pd.DataFrame:
    if count <= 0:
        return frame.head(0).copy()
    mask = ~frame["source_id"].astype(str).isin(used_source_ids)
    chosen = frame.loc[mask].head(count).copy()
    used_source_ids.update(chosen["source_id"].astype(str).tolist())
    return chosen


def _review_quotas(config: dict[str, Any], families: list[str]) -> tuple[dict[str, int], pd.DataFrame]:
    total = int(config["inference"]["review_total"])
    minimum = int(config["inference"]["review_min_per_family"])
    maximum = int(config["inference"]["review_max_per_family"])
    recalls = _family_recalls(config, families)
    weights = {family: 1.0 / max(recalls.get(family, 0.0), 0.05) for family in families}
    quotas = _bounded_weighted_quotas(weights, total, minimum, maximum)
    summary = pd.DataFrame(
        [
            {
                "review_target_family": family,
                "validation_recall": recalls.get(family),
                "quota_weight": weights[family],
                "review_quota": quotas[family],
            }
            for family in families
        ]
    )
    return quotas, summary


def _family_recalls(config: dict[str, Any], families: list[str]) -> dict[str, float]:
    report_path = project_path(config["training"]["hybrid_family_report"])
    if not report_path.exists():
        return {family: 1.0 for family in families}
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if "per_class_recall" in report:
        return {family: float(report["per_class_recall"].get(family, 1.0)) for family in families}
    recalls: dict[str, float] = {}
    for family in families:
        family_report = report.get(family, {})
        recalls[family] = float(family_report.get("recall", 1.0))
    return recalls


def _bounded_weighted_quotas(weights: dict[str, float], total: int, minimum: int, maximum: int) -> dict[str, int]:
    quotas = {family: minimum for family in weights}
    remaining = total - sum(quotas.values())
    while remaining > 0:
        available = [family for family in weights if quotas[family] < maximum]
        if not available:
            raise ValueError("Review quota bounds cannot satisfy requested review_total")
        available_weight = sum(weights[family] for family in available)
        raw = {family: remaining * weights[family] / available_weight for family in available}
        increments = {family: min(maximum - quotas[family], int(raw[family])) for family in available}
        if sum(increments.values()) == 0:
            family = max(available, key=lambda item: raw[item])
            increments[family] = 1
        for family, increment in increments.items():
            if remaining <= 0:
                break
            increment = min(increment, remaining, maximum - quotas[family])
            quotas[family] += increment
            remaining -= increment
    return quotas


def _write_review_summary(quota_summary: pd.DataFrame, ranked: pd.DataFrame, config: dict[str, Any]) -> None:
    path = project_path(config["inference"]["review_summary_csv"])
    path.parent.mkdir(parents=True, exist_ok=True)
    selected = ranked.groupby("review_target_family").size().rename("selected_count").reset_index()
    summary = quota_summary.merge(selected, on="review_target_family", how="left").fillna({"selected_count": 0})
    summary["score_rule"] = config["inference"].get("family_score_rule", "p_rare_x_p_family")
    summary["review_total"] = int(config["inference"]["review_total"])
    summary.to_csv(path, index=False)


def write_rankings(rankings: pd.DataFrame, config: dict[str, Any]) -> tuple[Path, Path]:
    parquet_path = project_path(config["inference"]["rankings_output"])
    csv_path = project_path(config["inference"]["rankings_csv"])
    parquet_path.parent.mkdir(parents=True, exist_ok=True)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    rankings.to_parquet(parquet_path, index=False)
    rankings.to_csv(csv_path, index=False)
    return parquet_path, csv_path


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Rank LoTSS DR3 rare morphology candidates.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--log-level", default="INFO")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    configure_logging(args.log_level)
    config = load_config(args.config)
    rankings = rank_candidates(config)
    parquet_path, csv_path = write_rankings(rankings, config)
    print(f"Wrote {len(rankings)} ranked candidates to {parquet_path} and {csv_path}.")


if __name__ == "__main__":
    main()
