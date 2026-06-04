from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

import pandas as pd
import yaml
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

from src.config import DEFAULT_CONFIG_PATH, load_config, project_path
from src.logging_utils import configure_logging


LOGGER = logging.getLogger(__name__)


def train_baseline(config: dict[str, Any]) -> dict[str, float]:
    features = pd.read_parquet(project_path(config["training"]["features_path"]))
    label_column = "target"
    if label_column not in features.columns:
        raise ValueError(f"Training features must include a '{label_column}' column.")
    x = features.drop(columns=[label_column])
    y = features[label_column].astype(int)
    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=float(config["training"]["test_fraction"]),
        random_state=int(config["project"]["random_seed"]),
        stratify=y,
    )
    model = XGBClassifier(
        **config["training"]["xgboost"],
        objective="binary:logistic",
        eval_metric="logloss",
        random_state=int(config["project"]["random_seed"]),
    )
    LOGGER.info("Training XGBoost baseline on %d rows", len(x_train))
    model.fit(x_train, y_train)
    scores = model.predict_proba(x_test)[:, 1]
    metrics = {
        "roc_auc": float(roc_auc_score(y_test, scores)),
        "average_precision": float(average_precision_score(y_test, scores)),
    }
    model_path = project_path(config["training"]["model_path"])
    metrics_path = project_path(config["training"]["metrics_path"])
    model_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    model.save_model(model_path)
    metrics_path.write_text(yaml.safe_dump(metrics, sort_keys=True), encoding="utf-8")
    return metrics


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train a baseline rare morphology classifier.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--log-level", default="INFO")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    configure_logging(args.log_level)
    config = load_config(args.config)
    metrics = train_baseline(config)
    print(f"Training complete: ROC AUC={metrics['roc_auc']:.4f}, AP={metrics['average_precision']:.4f}.")


if __name__ == "__main__":
    main()
