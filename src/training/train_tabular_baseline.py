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
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder

from src.config import DEFAULT_CONFIG_PATH, load_config, project_path
from src.logging_utils import configure_logging
from src.validation.artifacts import write_model_metadata


LOGGER = logging.getLogger(__name__)

FEATURE_COLUMNS = [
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


def _load_features(config: dict[str, Any]) -> pd.DataFrame:
    manifest_path = project_path(config["training"]["rare_training_manifest"])
    manifest = pd.read_parquet(manifest_path)
    if manifest.empty:
        raise ValueError(f"Training manifest is empty: {manifest_path}")
    missing = set(FEATURE_COLUMNS + ["family_label", "source_id"]).difference(manifest.columns)
    if missing:
        raise ValueError(f"Training manifest missing required columns: {sorted(missing)}")
    return manifest.copy()


def _feature_matrix(frame: pd.DataFrame) -> pd.DataFrame:
    features = frame[FEATURE_COLUMNS].copy()
    for column in FEATURE_COLUMNS:
        features[column] = pd.to_numeric(features[column], errors="coerce")
    return features.replace([np.inf, -np.inf], np.nan)


def _split(X: pd.DataFrame, y: pd.Series, seed: int, test_fraction: float):
    counts = y.value_counts()
    if len(counts) < 2:
        raise ValueError("Need at least two classes for stratified training.")
    if (counts < 2).any():
        raise ValueError(f"Every class needs at least two rows for stratified split: {counts.to_dict()}")
    return train_test_split(X, y, test_size=test_fraction, random_state=seed, stratify=y)


def _report_dict(y_true, y_pred, labels: list[str], model_type: str, fallback_reason: str | None) -> dict[str, Any]:
    report = classification_report(y_true, y_pred, labels=labels, output_dict=True, zero_division=0)
    report["macro_f1"] = float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0))
    report["model_type"] = model_type
    report["fallback_reason"] = fallback_reason
    return report


def _prediction_frame(base: pd.DataFrame, y_true: pd.Series, y_pred: np.ndarray, probabilities: np.ndarray, labels: list[str]) -> pd.DataFrame:
    output = base[["source_id", "source_name", "family_label", "subtype_label", "confidence_label"]].copy()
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
        for col_index, pred_label in enumerate(labels):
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


def _feature_importance(model: Pipeline, task: str) -> pd.DataFrame:
    classifier = model.named_steps["classifier"]
    values = getattr(classifier, "feature_importances_", None)
    if values is None:
        values = np.zeros(len(FEATURE_COLUMNS), dtype=float)
    return pd.DataFrame({"task": task, "feature": FEATURE_COLUMNS, "importance": values})


def _save_pickle(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as stream:
        pickle.dump(payload, stream)


def train_tabular_baseline(config: dict[str, Any]) -> None:
    seed = int(config["project"]["random_seed"])
    test_fraction = float(config["training"]["test_fraction"])
    manifest = _load_features(config)
    X = _feature_matrix(manifest)
    binary_y = np.where(manifest["family_label"].eq("BACKGROUND"), "BACKGROUND", "RARE")
    family_y = manifest["family_label"].astype(str)
    binary_labels = ["RARE", "BACKGROUND"]
    family_labels = [label for label in FAMILY_LABELS if label in set(family_y)]

    binary_outputs = _train_task(
        X,
        pd.Series(binary_y, index=manifest.index),
        manifest,
        binary_labels,
        seed,
        test_fraction,
        task="binary",
        training_manifest_path=project_path(config["training"]["rare_training_manifest"]),
        model_path=project_path(config["training"]["tabular_binary_model"]),
        report_path=project_path(config["training"]["tabular_binary_report"]),
        predictions_path=project_path(config["training"]["tabular_binary_predictions"]),
        confusion_path=project_path(config["training"]["tabular_binary_confusion_matrix"]),
    )
    family_outputs = _train_task(
        X,
        family_y,
        manifest,
        family_labels,
        seed,
        test_fraction,
        task="family",
        training_manifest_path=project_path(config["training"]["rare_training_manifest"]),
        model_path=project_path(config["training"]["tabular_family_model"]),
        report_path=project_path(config["training"]["tabular_family_report"]),
        predictions_path=project_path(config["training"]["tabular_family_predictions"]),
        confusion_path=project_path(config["training"]["tabular_family_confusion_matrix"]),
    )
    importance = pd.concat([binary_outputs, family_outputs], ignore_index=True)
    importance_path = project_path(config["training"]["tabular_feature_importance"])
    importance_path.parent.mkdir(parents=True, exist_ok=True)
    importance.to_csv(importance_path, index=False)


def _train_task(
    X: pd.DataFrame,
    y: pd.Series,
    manifest: pd.DataFrame,
    labels: list[str],
    seed: int,
    test_fraction: float,
    task: str,
    training_manifest_path: Path,
    model_path: Path,
    report_path: Path,
    predictions_path: Path,
    confusion_path: Path,
) -> pd.DataFrame:
    X_train, X_val, y_train_raw, y_val_raw = _split(X, y, seed, test_fraction)
    encoder = LabelEncoder()
    encoder.fit(labels)
    y_train = encoder.transform(y_train_raw)
    model, model_type, fallback_reason = _make_estimator(seed, task, len(labels))
    LOGGER.info("Training %s tabular classifier with %s on %d rows.", task, model_type, len(X_train))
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
    pred_encoded = model.predict(X_val)
    pred_labels = encoder.inverse_transform(pred_encoded.astype(int))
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
    _save_pickle(model_path, {"model": model, "label_encoder": encoder, "feature_columns": FEATURE_COLUMNS, "labels": labels})
    write_model_metadata(
        model_path,
        model_type=model_type,
        training_manifest_path=training_manifest_path,
        feature_columns=FEATURE_COLUMNS,
        label_set=labels,
        random_state=seed,
        n_train=len(X_train),
        n_validation=len(X_val),
        metrics_summary={"macro_f1": report["macro_f1"], "fallback_reason": fallback_reason},
    )
    return _feature_importance(model, task)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train tabular rare-vs-background and family baseline classifiers.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--log-level", default="INFO")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    configure_logging(args.log_level)
    config = load_config(args.config)
    train_tabular_baseline(config)
    print("Trained tabular baseline models.")


if __name__ == "__main__":
    main()
