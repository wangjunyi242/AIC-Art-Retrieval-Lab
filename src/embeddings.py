from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
from PIL import Image
from sentence_transformers import SentenceTransformer
from transformers import AutoImageProcessor, AutoModel

from .config import IMAGE_MODEL_NAME, TEXT_MODEL_NAME


@lru_cache(maxsize=1)
def load_text_encoder() -> SentenceTransformer:
    return SentenceTransformer(TEXT_MODEL_NAME, trust_remote_code=True)


@lru_cache(maxsize=1)
def load_image_encoder() -> tuple[AutoImageProcessor, AutoModel]:
    processor = AutoImageProcessor.from_pretrained(IMAGE_MODEL_NAME)
    model = AutoModel.from_pretrained(IMAGE_MODEL_NAME)
    model.eval()
    return processor, model


def embed_texts(texts: Iterable[str], batch_size: int = 32) -> np.ndarray:
    model = load_text_encoder()
    embeddings = model.encode(
        list(texts),
        batch_size=batch_size,
        normalize_embeddings=False,
        convert_to_numpy=True,
        show_progress_bar=False,
    )
    return np.asarray(embeddings, dtype=np.float32)


def _embed_image_batch(image_paths: list[Path], device: torch.device) -> np.ndarray:
    processor, model = load_image_encoder()
    images = []
    valid_positions: list[int] = []
    for position, image_path in enumerate(image_paths):
        if image_path.exists():
            try:
                with Image.open(image_path) as image:
                    images.append(image.convert("RGB"))
                    valid_positions.append(position)
            except Exception:  # noqa: BLE001
                # Keep this position as an all-zero fallback vector.
                continue
    if not images:
        return np.zeros((len(image_paths), 384), dtype=np.float32)

    inputs = processor(images=images, return_tensors="pt")
    inputs = {key: value.to(device) for key, value in inputs.items()}
    model = model.to(device)
    with torch.no_grad():
        outputs = model(**inputs)
        if hasattr(outputs, "pooler_output") and outputs.pooler_output is not None:
            embeddings = outputs.pooler_output
        else:
            embeddings = outputs.last_hidden_state[:, 0]
    batch_vectors = embeddings.detach().cpu().numpy().astype(np.float32)
    ordered = np.zeros((len(image_paths), batch_vectors.shape[1]), dtype=np.float32)
    for output_position, input_position in enumerate(valid_positions):
        ordered[input_position] = batch_vectors[output_position]
    return ordered


def embed_images(image_paths: Iterable[str | Path], batch_size: int = 16) -> np.ndarray:
    resolved_paths = [Path(path) for path in image_paths]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    batches: list[np.ndarray] = []
    for start in range(0, len(resolved_paths), batch_size):
        batch = resolved_paths[start : start + batch_size]
        batch_embeddings = _embed_image_batch(batch, device)
        batches.append(batch_embeddings)
    if not batches:
        return np.empty((0, 384), dtype=np.float32)
    return np.concatenate(batches, axis=0).astype(np.float32)


def l2_normalize(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-12)
    return vectors / norms
