from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

from src.config import DEFAULT_CONFIG_PATH, load_config, project_path
from src.logging_utils import configure_logging


LOGGER = logging.getLogger(__name__)


def _select_device(config: dict[str, Any]):
    import torch

    requested = str(config["training"].get("image_embedding_device", "auto")).lower()
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _build_encoder(config: dict[str, Any], device):
    import torch
    from torchvision import models, transforms

    model_name = str(config["training"].get("image_embedding_model", "resnet18")).lower()
    pretrained = bool(config["training"].get("image_embedding_pretrained", True))
    if model_name != "resnet18":
        raise ValueError(f"Unsupported image embedding model: {model_name}")
    weights = models.ResNet18_Weights.DEFAULT if pretrained else None
    model = models.resnet18(weights=weights)
    encoder = torch.nn.Sequential(*list(model.children())[:-1]).to(device)
    encoder.eval()
    if weights is not None:
        transform = weights.transforms()
    else:
        transform = transforms.Compose(
            [
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        )
    return encoder, transform


def _load_image(path: Path, transform):
    image = Image.open(path).convert("RGB")
    return transform(image)


def _valid_manifest_rows(manifest: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    failures = []
    for _, row in manifest.iterrows():
        png_path = Path(str(row["png_path"]))
        if png_path.exists():
            rows.append(row)
        else:
            failures.append(
                {
                    "source_id": row.get("source_id"),
                    "png_path": str(png_path),
                    "error_type": "missing_png",
                    "error_message": "PNG path does not exist",
                }
            )
    valid = pd.DataFrame(rows).reset_index(drop=True)
    failed = pd.DataFrame(failures)
    return valid, failed


def extract_image_embeddings(config: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    import torch

    manifest_path = project_path(config["training"]["rare_training_manifest"])
    manifest = pd.read_parquet(manifest_path)
    if manifest.empty:
        raise ValueError(f"Training manifest is empty: {manifest_path}")
    required = {"source_id", "png_path"}
    missing = required.difference(manifest.columns)
    if missing:
        raise ValueError(f"Training manifest missing required columns: {sorted(missing)}")
    valid, failures = _valid_manifest_rows(manifest)
    if valid.empty:
        raise ValueError("No valid PNG paths found for image embedding extraction")
    device = _select_device(config)
    LOGGER.info("Extracting image embeddings on device=%s", device)
    encoder, transform = _build_encoder(config, device)
    batch_size = int(config["training"].get("image_embedding_batch_size", 32))
    embedding_rows: list[dict[str, Any]] = []
    failed_rows = failures.to_dict("records")
    for start in tqdm(range(0, len(valid), batch_size), desc="Extracting image embeddings"):
        batch = valid.iloc[start:start + batch_size]
        tensors = []
        batch_rows = []
        for _, row in batch.iterrows():
            path = Path(str(row["png_path"]))
            try:
                tensors.append(_load_image(path, transform))
                batch_rows.append(row)
            except Exception as exc:
                LOGGER.warning("Could not load PNG for %s: %s", row["source_id"], exc)
                failed_rows.append(
                    {
                        "source_id": row["source_id"],
                        "png_path": str(path),
                        "error_type": "image_load_failed",
                        "error_message": str(exc),
                    }
                )
        if not tensors:
            continue
        images = torch.stack(tensors).to(device)
        with torch.no_grad():
            embeddings = encoder(images).flatten(1).detach().cpu().numpy()
        for row, vector in zip(batch_rows, embeddings, strict=True):
            output_row: dict[str, Any] = {
                "source_id": row["source_id"],
                "source_name": row.get("source_name"),
                "family_label": row.get("family_label"),
                "png_path": row.get("png_path"),
            }
            output_row.update({f"embedding_{index:04d}": float(value) for index, value in enumerate(vector)})
            embedding_rows.append(output_row)
    embeddings = pd.DataFrame(embedding_rows)
    failures = pd.DataFrame(failed_rows, columns=["source_id", "png_path", "error_type", "error_message"])
    summary = pd.DataFrame(
        [
            {
                "manifest_rows": len(manifest),
                "valid_png_rows": len(valid),
                "embedding_rows": len(embeddings),
                "failed_rows": len(failures),
                "embedding_dim": max(len([column for column in embeddings.columns if column.startswith("embedding_")]), 0),
                "model": config["training"].get("image_embedding_model", "resnet18"),
                "pretrained": bool(config["training"].get("image_embedding_pretrained", True)),
                "device": str(device),
            }
        ]
    )
    return embeddings, failures, summary


def write_outputs(embeddings: pd.DataFrame, failures: pd.DataFrame, summary: pd.DataFrame, config: dict[str, Any]) -> None:
    output_path = project_path(config["training"]["image_embeddings"])
    failures_path = project_path(config["training"]["image_embedding_failures"])
    summary_path = project_path(config["training"]["image_embedding_summary"])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    failures_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    embeddings.to_parquet(output_path, index=False)
    failures.to_csv(failures_path, index=False)
    summary.to_csv(summary_path, index=False)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Extract CNN image embeddings from rendered radio cutout PNGs.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--log-level", default="INFO")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    configure_logging(args.log_level)
    config = load_config(args.config)
    embeddings, failures, summary = extract_image_embeddings(config)
    write_outputs(embeddings, failures, summary, config)
    print(f"Wrote {len(embeddings)} image embeddings; {len(failures)} failures.")


if __name__ == "__main__":
    main()
