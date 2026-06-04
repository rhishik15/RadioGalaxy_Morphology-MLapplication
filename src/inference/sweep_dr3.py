from __future__ import annotations

import argparse
import json
import logging
import pickle
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder

from src.config import ALLOWED_FAMILY_LABELS, DEFAULT_CONFIG_PATH, PROJECT_ROOT, load_config, project_path
from src.logging_utils import configure_logging
from src.validation.artifacts import load_model_metadata


LOGGER = logging.getLogger(__name__)

TABULAR_COLUMNS = [
    "snr",
    "flux_ratio",
    "major_axis",
    "minor_axis",
    "axis_ratio",
    "Total_flux",
    "Peak_flux",
    "Isl_rms",
    "angular_size_arcsec",
    "linear_size_kpc",
]

FAMILY_LABELS = [
    "MISC1",
    "MISC2_ORC",
    "GDDRG",
    "WINGED_CANDIDATE",
    "WINGED_CONFIRMED",
    "NAT",
    "WAT",
    "BACKGROUND",
]

OUTPUT_COLUMNS = [
    "source_id",
    "source_name",
    "ra_deg",
    "dec_deg",
    "predicted_family",
    "p_rare",
    "p_MISC1",
    "p_MISC2_ORC",
    "p_GDDRG",
    "p_WINGED_CANDIDATE",
    "p_WINGED_CONFIRMED",
    "p_NAT",
    "p_WAT",
    "p_BACKGROUND",
    "confidence",
    "uncertainty",
    "snr",
    "flux_ratio",
    "major_axis",
    "axis_ratio",
    "cutout_png_path",
    "inspection_priority",
]


def _load_pickle(path: Path) -> Any:
    _validate_trusted_artifact_path(path)
    print(f"Warning: loading trusted local pickle artifact only: {path}")
    with path.open("rb") as stream:
        return pickle.load(stream)


def _load_model_artifact(path: Path, expected_labels: list[str] | None = None) -> tuple[Any, dict[str, Any]]:
    metadata = load_model_metadata(path)
    if expected_labels is not None and list(metadata["label_set"]) != expected_labels:
        raise ValueError(f"Model label set mismatch for {path}: {metadata['label_set']} != {expected_labels}")
    return _load_pickle(path), metadata


def _model_from_payload(payload: Any) -> Any:
    if isinstance(payload, dict) and "model" in payload:
        return payload["model"]
    return payload


def _labels_from_payload(payload: Any, fallback: list[str]) -> list[str]:
    if isinstance(payload, dict) and "labels" in payload:
        return list(payload["labels"])
    return fallback


def _load_optional_pickle(path: Path) -> Any | None:
    if not path.exists():
        LOGGER.warning("Optional model not found: %s", path)
        return None
    return _load_pickle(path)


def _load_optional_model_artifact(path: Path, expected_labels: list[str] | None = None) -> tuple[Any, dict[str, Any]] | tuple[None, None]:
    if not path.exists():
        LOGGER.warning("Optional model not found: %s", path)
        return None, None
    return _load_model_artifact(path, expected_labels)


def _source_frame(candidates: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    frame = candidates.copy()
    frame["source_id"] = frame["Source_Name"].astype(str)
    frame["source_name"] = frame["Source_Name"].astype(str)
    frame["ra_deg"] = pd.to_numeric(frame["RA"], errors="coerce")
    frame["dec_deg"] = pd.to_numeric(frame["DEC"], errors="coerce")
    frame["angular_size_arcsec"] = pd.to_numeric(frame.get("major_axis"), errors="coerce")
    frame["linear_size_kpc"] = np.nan
    png_dir = project_path(config["cutouts"]["png_model_dir"])
    frame["cutout_png_path"] = frame["source_id"].map(lambda source_id: str(png_dir / f"{source_id}.png"))
    for column in TABULAR_COLUMNS:
        if column not in frame.columns:
            frame[column] = np.nan
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    return frame


def _embedding_feature_frame(config: dict[str, Any]) -> tuple[pd.DataFrame, list[str]]:
    embeddings_path = project_path(config["inference"].get("image_embeddings", config["training"]["image_embeddings"]))
    if not embeddings_path.exists():
        LOGGER.warning("Image embeddings not found; hybrid scores will use tabular fallback: %s", embeddings_path)
        return pd.DataFrame(columns=["source_id"]), []
    embeddings = pd.read_parquet(embeddings_path)
    if embeddings.empty or "source_id" not in embeddings.columns:
        return pd.DataFrame(columns=["source_id"]), []
    if embeddings["source_id"].astype(str).duplicated().any():
        raise ValueError(f"Image embeddings contain duplicate source_id values: {embeddings_path}")
    if "embedding" in embeddings.columns:
        vectors = embeddings["embedding"].map(_coerce_vector).tolist()
        if not vectors:
            return pd.DataFrame(columns=["source_id"]), []
        width = len(vectors[0])
        if any(len(vector) != width for vector in vectors):
            raise ValueError("Embedding vectors have inconsistent lengths")
        columns = [f"embedding_{index:04d}" for index in range(width)]
        frame = pd.DataFrame(np.vstack(vectors), columns=columns)
        frame.insert(0, "source_id", embeddings["source_id"].astype(str).to_numpy())
        return frame, columns
    columns = [column for column in embeddings.columns if column.startswith("embedding_")]
    if not columns:
        return pd.DataFrame(columns=["source_id"]), []
    frame = embeddings[["source_id", *columns]].copy()
    frame["source_id"] = frame["source_id"].astype(str)
    frame[columns] = frame[columns].replace([np.inf, -np.inf], np.nan)
    return frame, columns


def _coerce_vector(value: Any) -> np.ndarray:
    if isinstance(value, np.ndarray):
        vector = value
    elif isinstance(value, list | tuple):
        vector = np.asarray(value)
    else:
        raise ValueError(f"Unsupported embedding vector value: {type(value).__name__}")
    if vector.ndim != 1:
        raise ValueError(f"Embedding vector must be 1D, got shape {vector.shape}")
    return vector.astype(float)


def _class_probability(model: Any, X: pd.DataFrame, labels: list[str], target_label: str) -> np.ndarray:
    probabilities = model.predict_proba(X)
    class_labels = _model_class_labels(model, labels, probabilities.shape[1])
    if target_label not in class_labels:
        return np.zeros(len(X), dtype=float)
    return probabilities[:, class_labels.index(target_label)]


def _family_probabilities(model: Any, X: pd.DataFrame, labels: list[str]) -> pd.DataFrame:
    probabilities = model.predict_proba(X)
    class_labels = _model_class_labels(model, labels, probabilities.shape[1])
    output = pd.DataFrame(0.0, index=X.index, columns=FAMILY_LABELS)
    for index, label in enumerate(class_labels):
        if label in output.columns:
            output.loc[:, label] = probabilities[:, index]
    return output


def _model_class_labels(model: Any, labels: list[str], probability_width: int) -> list[str]:
    classes = getattr(model.named_steps["classifier"], "classes_", np.arange(probability_width))
    classes_array = np.asarray(classes)
    if np.issubdtype(classes_array.dtype, np.integer):
        encoder = LabelEncoder()
        encoder.fit(labels)
        return list(encoder.inverse_transform(classes_array.astype(int)))
    return [str(value) for value in classes_array]


def _fallback_family_probs(p_rare: pd.Series) -> pd.DataFrame:
    output = pd.DataFrame(0.0, index=p_rare.index, columns=FAMILY_LABELS)
    output["BACKGROUND"] = 1.0 - p_rare
    rare_labels = [label for label in FAMILY_LABELS if label != "BACKGROUND"]
    rare_share = p_rare / float(len(rare_labels))
    for label in FAMILY_LABELS:
        if label != "BACKGROUND":
            output[label] = rare_share
    return output


def _read_hybrid_features(config: dict[str, Any]) -> list[str]:
    path = project_path(config["training"]["hybrid_feature_columns"])
    payload = json.loads(path.read_text(encoding="utf-8"))
    return list(payload["features"])


def _validate_trusted_artifact_path(path: Path) -> None:
    resolved = path.resolve()
    root = PROJECT_ROOT.resolve()
    if root not in resolved.parents and resolved != root:
        raise ValueError(f"Refusing to load pickle artifact outside project root: {path}")


def _validate_feature_order(X: pd.DataFrame, expected: list[str], context: str) -> None:
    actual = list(X.columns)
    if actual != expected:
        raise ValueError(f"{context} feature order mismatch. Expected {expected[:5]}... ({len(expected)} total), got {actual[:5]}... ({len(actual)} total)")


def _validate_probabilities(values: pd.DataFrame | pd.Series, context: str) -> pd.Series:
    if isinstance(values, pd.Series):
        invalid = ~np.isfinite(values.to_numpy())
        invalid |= (values < 0.0).to_numpy() | (values > 1.0).to_numpy()
        return pd.Series(invalid, index=values.index, name=f"invalid_{context}")
    invalid = ~np.isfinite(values.to_numpy()).all(axis=1)
    invalid |= (values < -1e-8).any(axis=1).to_numpy() | (values > 1.0 + 1e-8).any(axis=1).to_numpy()
    row_sums = values.sum(axis=1)
    invalid |= ~np.isclose(row_sums.to_numpy(), 1.0, atol=1e-5)
    return pd.Series(invalid, index=values.index, name=f"invalid_{context}")


def sweep_dr3(config: dict[str, Any]) -> pd.DataFrame:
    candidates = pd.read_parquet(project_path(config["catalog"]["dr3_candidates"]))
    frame = _source_frame(candidates, config)
    if frame["source_id"].duplicated().any():
        LOGGER.warning("Duplicate source_id values found during inference; duplicates will be rejected.")
    hybrid_binary_path = project_path(config["training"]["hybrid_binary_model"])
    hybrid_family_path = project_path(config["training"]["hybrid_family_model"])
    label_encoder_path = project_path(config["training"]["hybrid_label_encoder"])
    hybrid_binary_payload, hybrid_binary_metadata = _load_model_artifact(hybrid_binary_path, ["RARE", "BACKGROUND"])
    hybrid_family_payload, hybrid_family_metadata = _load_model_artifact(hybrid_family_path)
    allowed_labels = list(config.get("labels", {}).get("allowed_family_labels", ALLOWED_FAMILY_LABELS))
    if any(label not in allowed_labels for label in hybrid_family_metadata["label_set"]):
        raise ValueError(f"Hybrid family model contains labels outside allowed set: {hybrid_family_metadata['label_set']}")
    label_payload, _ = _load_model_artifact(label_encoder_path)
    tabular_binary_payload, tabular_binary_metadata = _load_optional_model_artifact(
        project_path(config["training"]["tabular_binary_model"]),
        ["RARE", "BACKGROUND"],
    )
    tabular_family_payload, tabular_family_metadata = _load_optional_model_artifact(project_path(config["training"]["tabular_family_model"]))
    hybrid_binary_model = _model_from_payload(hybrid_binary_payload)
    hybrid_family_model = _model_from_payload(hybrid_family_payload)
    tabular_binary_model = _model_from_payload(tabular_binary_payload) if tabular_binary_payload is not None else None
    tabular_family_model = _model_from_payload(tabular_family_payload) if tabular_family_payload is not None else None
    binary_labels = list(label_payload.get("binary_labels", ["RARE", "BACKGROUND"]))
    family_labels = list(label_payload.get("family_labels", FAMILY_LABELS))
    embedding_frame, _ = _embedding_feature_frame(config)
    merged = frame[["source_id", *TABULAR_COLUMNS]].merge(embedding_frame, on="source_id", how="left")
    hybrid_feature_columns = list(hybrid_binary_metadata["feature_columns"])
    if hybrid_feature_columns != list(hybrid_family_metadata["feature_columns"]):
        raise ValueError("Hybrid binary and family models have different feature column order")
    if not embedding_frame.empty:
        missing_hybrid = set(hybrid_feature_columns).difference(merged.columns)
        if missing_hybrid:
            raise ValueError(f"Image embeddings do not match expected hybrid feature width/order; missing {sorted(missing_hybrid)[:10]}")
    has_hybrid_features = bool(hybrid_feature_columns) and set(hybrid_feature_columns).issubset(merged.columns)
    has_image = pd.Series(False, index=frame.index)
    p_rare = pd.Series(np.nan, index=frame.index, dtype=float)
    family_probs = pd.DataFrame(np.nan, index=frame.index, columns=FAMILY_LABELS)
    if has_hybrid_features:
        has_image = merged[hybrid_feature_columns].filter(like="embedding_").notna().any(axis=1)
        if has_image.any():
            hybrid_X = merged.loc[has_image, hybrid_feature_columns].replace([np.inf, -np.inf], np.nan)
            _validate_feature_order(hybrid_X, hybrid_feature_columns, "hybrid inference")
            p_rare.loc[has_image] = _class_probability(hybrid_binary_model, hybrid_X, binary_labels, "RARE")
            family_probs.loc[has_image, FAMILY_LABELS] = _family_probabilities(hybrid_family_model, hybrid_X, family_labels)
    fallback_mask = p_rare.isna()
    if fallback_mask.any():
        if tabular_binary_model is None:
            raise FileNotFoundError("Tabular fallback model is required for DR3 rows without image embeddings")
        tabular_feature_columns = list(tabular_binary_metadata["feature_columns"]) if tabular_binary_metadata else TABULAR_COLUMNS
        missing_tabular = set(tabular_feature_columns).difference(frame.columns)
        if missing_tabular:
            raise ValueError(f"Missing tabular fallback features: {sorted(missing_tabular)}")
        tabular_X = frame[tabular_feature_columns].replace([np.inf, -np.inf], np.nan)
        _validate_feature_order(tabular_X, tabular_feature_columns, "tabular fallback inference")
        p_rare.loc[fallback_mask] = _class_probability(tabular_binary_model, tabular_X.loc[fallback_mask], ["RARE", "BACKGROUND"], "RARE")
        if tabular_family_model is not None:
            tabular_family_labels = _labels_from_payload(tabular_family_payload, FAMILY_LABELS)
            if tabular_family_metadata and list(tabular_family_metadata["feature_columns"]) != tabular_feature_columns:
                raise ValueError("Tabular binary and family models have different feature column order")
            family_probs.loc[fallback_mask, FAMILY_LABELS] = _family_probabilities(
                tabular_family_model,
                tabular_X.loc[fallback_mask],
                tabular_family_labels,
            )
        else:
            family_probs.loc[fallback_mask, FAMILY_LABELS] = _fallback_family_probs(p_rare.loc[fallback_mask])
    family_probs = family_probs.fillna(0.0)
    predicted_family = family_probs.idxmax(axis=1)
    predicted_family_probability = family_probs.max(axis=1)
    result = pd.DataFrame(
        {
            "source_id": frame["source_id"],
            "source_name": frame["source_name"],
            "ra_deg": frame["ra_deg"],
            "dec_deg": frame["dec_deg"],
            "predicted_family": predicted_family,
            "p_rare": p_rare.clip(0.0, 1.0),
            "p_MISC1": family_probs["MISC1"],
            "p_MISC2_ORC": family_probs["MISC2_ORC"],
            "p_GDDRG": family_probs["GDDRG"],
            "p_WINGED_CANDIDATE": family_probs["WINGED_CANDIDATE"],
            "p_WINGED_CONFIRMED": family_probs["WINGED_CONFIRMED"],
            "p_NAT": family_probs["NAT"],
            "p_WAT": family_probs["WAT"],
            "p_BACKGROUND": family_probs["BACKGROUND"],
            "confidence": predicted_family_probability,
            "uncertainty": 1.0 - predicted_family_probability,
            "snr": frame["snr"],
            "flux_ratio": frame["flux_ratio"],
            "major_axis": frame["major_axis"],
            "axis_ratio": frame["axis_ratio"],
            "cutout_png_path": frame["cutout_png_path"],
        }
    )
    result["inspection_priority"] = (
        result["p_rare"] * 0.45
        + result["confidence"] * 0.35
        + (1.0 - result["p_BACKGROUND"]) * 0.20
    )
    return _filter_invalid_inference_rows(result[OUTPUT_COLUMNS], config)


def _filter_invalid_inference_rows(result: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    rejected = pd.Series(False, index=result.index)
    reasons = pd.Series("", index=result.index, dtype=object)
    duplicate_source = result["source_id"].duplicated(keep=False)
    rejected |= duplicate_source
    reasons.loc[duplicate_source] = reasons.loc[duplicate_source].map(lambda value: _join_reason(value, "duplicate_source_id"))
    prob_columns = [
        "p_rare",
        "p_MISC1",
        "p_MISC2_ORC",
        "p_GDDRG",
        "p_WINGED_CANDIDATE",
        "p_WINGED_CONFIRMED",
        "p_NAT",
        "p_WAT",
        "p_BACKGROUND",
    ]
    invalid_p_rare = _validate_probabilities(result["p_rare"], "p_rare")
    invalid_family_probs = _validate_probabilities(result[[column for column in prob_columns if column != "p_rare"]], "family_probabilities")
    invalid_confidence = ~np.isfinite(result["confidence"].to_numpy()) | ~np.isfinite(result["uncertainty"].to_numpy())
    for mask, reason in [
        (invalid_p_rare, "invalid_p_rare"),
        (invalid_family_probs, "invalid_family_probabilities"),
        (pd.Series(invalid_confidence, index=result.index), "invalid_confidence_uncertainty"),
    ]:
        rejected |= mask
        reasons.loc[mask] = reasons.loc[mask].map(lambda value: _join_reason(value, reason))
    rejected_rows = result.loc[rejected].copy()
    if not rejected_rows.empty:
        rejected_rows["rejection_reason"] = reasons.loc[rejected].to_numpy()
    rejected_path = project_path("reports/candidate_rankings/inference_rejected_rows.csv")
    summary_path = project_path("reports/candidate_rankings/inference_validation_summary.csv")
    rejected_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    rejected_rows.to_csv(rejected_path, index=False)
    summary = pd.DataFrame(
        [
            {"metric": "total_rows", "value": len(result)},
            {"metric": "accepted_rows", "value": int((~rejected).sum())},
            {"metric": "rejected_rows", "value": int(rejected.sum())},
        ]
    )
    summary.to_csv(summary_path, index=False)
    return result.loc[~rejected].reset_index(drop=True)


def _join_reason(value: object, reason: str) -> str:
    current = "" if pd.isna(value) else str(value)
    if not current:
        return reason
    if reason in current.split(";"):
        return current
    return f"{current};{reason}"


def write_outputs(rankings: pd.DataFrame, config: dict[str, Any]) -> None:
    parquet_path = project_path(config["inference"].get("scored_candidates_output", config["inference"]["rankings_output"]))
    csv_config = config["inference"].get("scored_candidates_csv")
    csv_path = project_path(csv_config) if csv_config else None
    parquet_path.parent.mkdir(parents=True, exist_ok=True)
    rankings.to_parquet(parquet_path, index=False)
    if csv_path is not None:
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        rankings.to_csv(csv_path, index=False)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Score DR3 candidates for rare radio morphology.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--log-level", default="INFO")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    configure_logging(args.log_level)
    config = load_config(args.config)
    rankings = sweep_dr3(config)
    write_outputs(rankings, config)
    print(f"Scored {len(rankings)} DR3 candidates.")


if __name__ == "__main__":
    main()
