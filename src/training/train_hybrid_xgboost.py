from __future__ import annotations

import argparse
import json
import logging
import pickle
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import classification_report, confusion_matrix, f1_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder

from src.config import DEFAULT_CONFIG_PATH, load_config, project_path
from src.logging_utils import configure_logging
from src.validation.artifacts import write_model_metadata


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

PREDICTION_BASE_COLUMNS = [
    "source_id",
    "source_name",
    "family_label",
    "subtype_label",
    "confidence_label",
]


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


def _embedding_feature_frame(embeddings: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    if "embedding" in embeddings.columns:
        vectors = embeddings["embedding"].map(_coerce_vector).tolist()
        if not vectors:
            raise ValueError("Embedding column contains no vectors")
        width = len(vectors[0])
        if any(len(vector) != width for vector in vectors):
            raise ValueError("Embedding vectors have inconsistent lengths")
        columns = [f"embedding_{index:04d}" for index in range(width)]
        frame = pd.DataFrame(np.vstack(vectors), columns=columns)
        frame.insert(0, "source_id", embeddings["source_id"].to_numpy())
        return frame, columns
    columns = [column for column in embeddings.columns if column.startswith("embedding_")]
    if not columns:
        raise ValueError("No embedding_* columns or embedding vector column found")
    frame = embeddings[["source_id", *columns]].copy()
    frame[columns] = frame[columns].replace([np.inf, -np.inf], np.nan)
    return frame, columns


def _load_inputs(config: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    manifest_path = project_path(config["training"]["rare_training_manifest"])
    embeddings_path = project_path(config["training"]["image_embeddings"])
    manifest = pd.read_parquet(manifest_path)
    embeddings = pd.read_parquet(embeddings_path)
    if manifest.empty:
        raise ValueError(f"Training manifest is empty: {manifest_path}")
    if embeddings.empty:
        raise ValueError(f"Image embeddings table is empty: {embeddings_path}")
    if "source_id" not in manifest.columns or "family_label" not in manifest.columns:
        raise ValueError("Training manifest must include source_id and family_label")
    if "source_id" not in embeddings.columns:
        raise ValueError("Image embeddings table must include source_id")
    missing_tabular = set(TABULAR_COLUMNS).difference(manifest.columns)
    if missing_tabular:
        raise ValueError(f"Training manifest missing tabular columns: {sorted(missing_tabular)}")
    embedding_features, embedding_columns = _embedding_feature_frame(embeddings)
    merged = manifest.merge(embedding_features, on="source_id", how="inner")
    if merged.empty:
        raise ValueError("No overlapping source_id values between image embeddings and training manifest")
    feature_columns = embedding_columns + TABULAR_COLUMNS
    for column in feature_columns:
        merged[column] = pd.to_numeric(merged[column], errors="coerce")
    X = merged[feature_columns].replace([np.inf, -np.inf], np.nan)
    return merged, X, feature_columns


def _make_estimator(seed: int, task: str, n_classes: int) -> tuple[Pipeline, str, str | None]:
    try:
        from xgboost import XGBClassifier
    except ImportError:
        LOGGER.exception("XGBoost import failed; falling back to RandomForest.")
        return _random_forest(seed), "random_forest", "xgboost_import_failed"
    params: dict[str, Any] = {
        "n_estimators": 300,
        "max_depth": 4,
        "learning_rate": 0.05,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "random_state": seed,
        "eval_metric": "logloss" if task == "binary" else "mlogloss",
    }
    if task == "binary":
        params["objective"] = "binary:logistic"
    else:
        params["objective"] = "multi:softprob"
        params["num_class"] = n_classes
    estimator = XGBClassifier(**params)
    return Pipeline([("imputer", SimpleImputer(strategy="median")), ("classifier", estimator)]), "xgboost", None


def _random_forest(seed: int) -> Pipeline:
    estimator = RandomForestClassifier(
        n_estimators=500,
        random_state=seed,
        class_weight="balanced",
        n_jobs=-1,
    )
    return Pipeline([("imputer", SimpleImputer(strategy="median")), ("classifier", estimator)])


def _split(X: pd.DataFrame, y: pd.Series, seed: int, test_fraction: float):
    counts = y.value_counts()
    if len(counts) < 2:
        raise ValueError("Need at least two classes for stratified training")
    if (counts < 2).any():
        raise ValueError(f"Every class needs at least two rows for stratified split: {counts.to_dict()}")
    return train_test_split(X, y, test_size=test_fraction, random_state=seed, stratify=y)


def _report_dict(y_true: pd.Series, y_pred: np.ndarray, labels: list[str], model_type: str, fallback_reason: str | None) -> dict[str, Any]:
    report = classification_report(y_true, y_pred, labels=labels, output_dict=True, zero_division=0)
    report["macro_f1"] = float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0))
    recalls = recall_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    report["per_class_recall"] = {label: float(value) for label, value in zip(labels, recalls, strict=True)}
    report["model_type"] = model_type
    report["fallback_reason"] = fallback_reason
    return report


def _prediction_frame(base: pd.DataFrame, y_true: pd.Series, y_pred: np.ndarray, probabilities: np.ndarray, labels: list[str]) -> pd.DataFrame:
    output = base[PREDICTION_BASE_COLUMNS].copy()
    output["y_true"] = y_true.to_numpy()
    output["y_pred"] = y_pred
    for index, label in enumerate(labels):
        output[f"prob_{label}"] = probabilities[:, index]
    return output


def _save_confusion_matrix(path: Path, matrix: np.ndarray, labels: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cell = 72
    left = 170
    top = 90
    width = left + cell * len(labels) + 30
    height = top + cell * len(labels) + 90
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    max_value = max(int(matrix.max()), 1)
    for row_index, true_label in enumerate(labels):
        y = top + row_index * cell
        draw.text((10, y + 24), true_label[:22], fill="black")
        for col_index, _ in enumerate(labels):
            x = left + col_index * cell
            intensity = int(255 - 180 * (matrix[row_index, col_index] / max_value))
            draw.rectangle((x, y, x + cell - 2, y + cell - 2), fill=(intensity, intensity, 255), outline="white")
            draw.text((x + 22, y + 24), str(int(matrix[row_index, col_index])), fill="black")
    for col_index, label in enumerate(labels):
        x = left + col_index * cell
        draw.text((x, 25), label[:10], fill="black")
    draw.text((left, height - 45), "Predicted label", fill="black")
    draw.text((10, top - 35), "True label", fill="black")
    image.save(path)


def _save_pickle(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as stream:
        pickle.dump(payload, stream)


def _feature_importance(model: Pipeline, task: str, feature_columns: list[str]) -> pd.DataFrame:
    classifier = model.named_steps["classifier"]
    values = getattr(classifier, "feature_importances_", None)
    if values is None:
        values = np.zeros(len(feature_columns), dtype=float)
    return pd.DataFrame({"task": task, "feature": feature_columns, "importance": values})


def _train_task(
    X: pd.DataFrame,
    y: pd.Series,
    manifest: pd.DataFrame,
    labels: list[str],
    feature_columns: list[str],
    seed: int,
    test_fraction: float,
    task: str,
    training_manifest_path: Path,
    model_path: Path,
    report_path: Path,
    predictions_path: Path,
    confusion_path: Path,
) -> tuple[LabelEncoder, pd.DataFrame]:
    X_train, X_val, y_train_raw, y_val_raw = _split(X, y, seed, test_fraction)
    encoder = LabelEncoder()
    encoder.fit(labels)
    y_train = encoder.transform(y_train_raw)
    model, model_type, fallback_reason = _make_estimator(seed, task, len(labels))
    LOGGER.info("Training %s hybrid classifier with %s on %d rows.", task, model_type, len(X_train))
    if fallback_reason is not None:
        print(f"XGBoost failed; falling back to RandomForest. See {report_path}")
    try:
        model.fit(X_train, y_train)
    except Exception as exc:
        if model_type != "xgboost":
            raise
        LOGGER.exception("XGBoost training failed; falling back to RandomForest.")
        print(f"XGBoost failed; falling back to RandomForest. See {report_path}")
        fallback_reason = f"xgboost_training_failed:{exc}"
        model_type = "random_forest"
        model = _random_forest(seed)
        model.fit(X_train, y_train)
    pred_encoded = model.predict(X_val).astype(int)
    pred_labels = encoder.inverse_transform(pred_encoded)
    probabilities = model.predict_proba(X_val)
    model_classes = encoder.inverse_transform(model.named_steps["classifier"].classes_.astype(int))
    aligned = np.zeros((len(X_val), len(labels)), dtype=float)
    for source_index, label in enumerate(model_classes):
        aligned[:, labels.index(label)] = probabilities[:, source_index]
    report = _report_dict(y_val_raw, pred_labels, labels, model_type, fallback_reason)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    val_manifest = manifest.loc[X_val.index].reset_index(drop=True)
    predictions = _prediction_frame(val_manifest, y_val_raw.reset_index(drop=True), pred_labels, aligned, labels)
    predictions_path.parent.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(predictions_path, index=False)
    matrix = confusion_matrix(y_val_raw, pred_labels, labels=labels)
    _save_confusion_matrix(confusion_path, matrix, labels)
    _save_pickle(model_path, {"model": model, "feature_columns": feature_columns, "labels": labels, "model_type": model_type})
    write_model_metadata(
        model_path,
        model_type=model_type,
        training_manifest_path=training_manifest_path,
        feature_columns=feature_columns,
        label_set=labels,
        random_state=seed,
        n_train=len(X_train),
        n_validation=len(X_val),
        metrics_summary={"macro_f1": report["macro_f1"], "fallback_reason": fallback_reason},
    )
    return encoder, _feature_importance(model, task, feature_columns)


def train_hybrid_xgboost(config: dict[str, Any]) -> None:
    seed = int(config["project"]["random_seed"])
    test_fraction = float(config["training"]["test_fraction"])
    manifest, X, feature_columns = _load_inputs(config)
    binary_y = pd.Series(np.where(manifest["family_label"].eq("BACKGROUND"), "BACKGROUND", "RARE"), index=manifest.index)
    family_y = manifest["family_label"].astype(str)
    binary_labels = ["RARE", "BACKGROUND"]
    family_labels = [label for label in FAMILY_LABELS if label in set(family_y)]
    binary_encoder, binary_importance = _train_task(
        X,
        binary_y,
        manifest,
        binary_labels,
        feature_columns,
        seed,
        test_fraction,
        "binary",
        project_path(config["training"]["rare_training_manifest"]),
        project_path(config["training"]["hybrid_binary_model"]),
        project_path(config["training"]["hybrid_binary_report"]),
        project_path(config["training"]["hybrid_binary_predictions"]),
        project_path(config["training"]["hybrid_binary_confusion_matrix"]),
    )
    family_encoder, family_importance = _train_task(
        X,
        family_y,
        manifest,
        family_labels,
        feature_columns,
        seed,
        test_fraction,
        "family",
        project_path(config["training"]["rare_training_manifest"]),
        project_path(config["training"]["hybrid_family_model"]),
        project_path(config["training"]["hybrid_family_report"]),
        project_path(config["training"]["hybrid_family_predictions"]),
        project_path(config["training"]["hybrid_family_confusion_matrix"]),
    )
    label_encoder_path = project_path(config["training"]["hybrid_label_encoder"])
    _save_pickle(
        label_encoder_path,
        {
            "binary": binary_encoder,
            "family": family_encoder,
            "binary_labels": binary_labels,
            "family_labels": family_labels,
        },
    )
    write_model_metadata(
        label_encoder_path,
        model_type="label_encoder",
        training_manifest_path=project_path(config["training"]["rare_training_manifest"]),
        feature_columns=[],
        label_set=family_labels,
        random_state=seed,
        n_train=0,
        n_validation=0,
        metrics_summary={"binary_labels": binary_labels, "family_labels": family_labels},
    )
    feature_columns_path = project_path(config["training"]["hybrid_feature_columns"])
    feature_columns_path.parent.mkdir(parents=True, exist_ok=True)
    feature_columns_path.write_text(json.dumps({"features": feature_columns}, indent=2), encoding="utf-8")
    importance = pd.concat([binary_importance, family_importance], ignore_index=True)
    importance_path = project_path(config["training"]["hybrid_feature_importance"])
    importance_path.parent.mkdir(parents=True, exist_ok=True)
    importance.to_csv(importance_path, index=False)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train hybrid image-embedding plus radio-feature classifiers.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--log-level", default="INFO")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    configure_logging(args.log_level)
    config = load_config(args.config)
    train_hybrid_xgboost(config)
    print("Trained hybrid baseline models.")


if __name__ == "__main__":
    main()
