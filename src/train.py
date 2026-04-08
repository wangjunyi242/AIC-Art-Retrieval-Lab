from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Callable

import numpy as np
import torch
from sklearn.metrics.pairwise import cosine_similarity
from torch.utils.data import DataLoader, TensorDataset

from .config import (
    DEFAULT_JOINT_DIM,
    DEFAULT_TEMPERATURE,
    JOINT_IMAGE_EMBEDDINGS_FILE,
    JOINT_TEXT_EMBEDDINGS_FILE,
    MODEL_WEIGHTS_FILE,
    RECALL_METRICS_FILE,
    TRAINING_CONFIG_FILE,
    TRAINING_HISTORY_FILE,
)
from .dataset import split_indices
from .model import DualProjectionModel, contrastive_loss, project_and_normalize


@dataclass
class TrainingConfig:
    learning_rate: float = 1e-3
    batch_size: int = 128
    joint_dim: int = DEFAULT_JOINT_DIM
    max_epochs: int = 20
    temperature: float = DEFAULT_TEMPERATURE
    validation_split: float = 0.1


def _device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _recall_at_k(similarity: np.ndarray, k: int) -> float:
    topk = np.argsort(-similarity, axis=1)[:, :k]
    labels = np.arange(similarity.shape[0])[:, None]
    return float(np.mean(np.any(topk == labels, axis=1)))


def train_projection_heads(
    text_embeddings: torch.Tensor,
    image_embeddings: torch.Tensor,
    config: TrainingConfig,
    progress_callback: Callable[[dict[str, float]], None] | None = None,
    stop_callback: Callable[[], bool] | None = None,
) -> tuple[DualProjectionModel, list[dict[str, float]], dict[str, float]]:
    device = _device()
    text_embeddings = text_embeddings.float()
    image_embeddings = image_embeddings.float()
    train_indices, val_indices, _ = split_indices(len(text_embeddings), train_ratio=1 - config.validation_split - 0.1, val_ratio=config.validation_split)

    train_dataset = TensorDataset(text_embeddings[train_indices], image_embeddings[train_indices])
    val_dataset = TensorDataset(text_embeddings[val_indices], image_embeddings[val_indices])

    train_loader = DataLoader(train_dataset, batch_size=config.batch_size, shuffle=True, drop_last=len(train_dataset) > config.batch_size)
    val_loader = DataLoader(val_dataset, batch_size=config.batch_size, shuffle=False)

    model = DualProjectionModel(text_embeddings.shape[1], image_embeddings.shape[1], config.joint_dim).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)

    history: list[dict[str, float]] = []
    metrics: dict[str, float] = {}

    for epoch in range(1, config.max_epochs + 1):
        if stop_callback and stop_callback():
            break

        model.train()
        running_loss = 0.0
        batches = 0
        for batch_text, batch_image in train_loader:
            batch_text = batch_text.to(device)
            batch_image = batch_image.to(device)
            optimizer.zero_grad(set_to_none=True)
            text_vectors, image_vectors = model(batch_text, batch_image)
            loss = contrastive_loss(text_vectors, image_vectors, temperature=config.temperature)
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item())
            batches += 1

        train_loss = running_loss / max(1, batches)

        model.eval()
        val_loss_total = 0.0
        val_batches = 0
        with torch.no_grad():
            for batch_text, batch_image in val_loader:
                batch_text = batch_text.to(device)
                batch_image = batch_image.to(device)
                text_vectors, image_vectors = model(batch_text, batch_image)
                loss = contrastive_loss(text_vectors, image_vectors, temperature=config.temperature)
                val_loss_total += float(loss.item())
                val_batches += 1

        val_loss = val_loss_total / max(1, val_batches)
        epoch_record = {"epoch": float(epoch), "train_loss": float(train_loss), "val_loss": float(val_loss)}
        history.append(epoch_record)
        if progress_callback:
            progress_callback(epoch_record)

    model.eval()
    val_text = text_embeddings[val_indices].to(device)
    val_image = image_embeddings[val_indices].to(device)
    with torch.no_grad():
        projected_text, projected_image = model(val_text, val_image)
    similarity = cosine_similarity(projected_text.cpu().numpy(), projected_image.cpu().numpy())
    metrics = {
        "recall_at_1": _recall_at_k(similarity, 1),
        "recall_at_5": _recall_at_k(similarity, min(5, similarity.shape[0])),
        "recall_at_10": _recall_at_k(similarity, min(10, similarity.shape[0])),
        "validation_size": float(len(val_indices)),
    }

    projected_text_all, projected_image_all = project_and_normalize(model, text_embeddings.to(device), image_embeddings.to(device))
    torch.save(model.state_dict(), MODEL_WEIGHTS_FILE)
    torch.save(projected_text_all, JOINT_TEXT_EMBEDDINGS_FILE)
    torch.save(projected_image_all, JOINT_IMAGE_EMBEDDINGS_FILE)
    TRAINING_CONFIG_FILE.write_text(json.dumps(config.__dict__, indent=2))
    TRAINING_HISTORY_FILE.write_text(json.dumps(history, indent=2))
    RECALL_METRICS_FILE.write_text(json.dumps(metrics, indent=2))
    return model.cpu(), history, metrics


def load_trained_projection_model(text_dim: int, image_dim: int, joint_dim: int) -> DualProjectionModel:
    model = DualProjectionModel(text_dim, image_dim, joint_dim)
    if MODEL_WEIGHTS_FILE.exists():
        state_dict = torch.load(MODEL_WEIGHTS_FILE, map_location="cpu")
        model.load_state_dict(state_dict)
    model.eval()
    return model


def load_training_history() -> list[dict[str, float]]:
    if not TRAINING_HISTORY_FILE.exists():
        return []
    return json.loads(TRAINING_HISTORY_FILE.read_text())


def load_recall_metrics() -> dict[str, float]:
    if not RECALL_METRICS_FILE.exists():
        return {}
    return json.loads(RECALL_METRICS_FILE.read_text())


def load_training_config() -> dict[str, float]:
    if not TRAINING_CONFIG_FILE.exists():
        return {}
    return json.loads(TRAINING_CONFIG_FILE.read_text())
