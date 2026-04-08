from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch

try:
    import faiss  # type: ignore
except Exception:  # noqa: BLE001
    faiss = None

from .config import JOINT_IMAGE_EMBEDDINGS_FILE, JOINT_TEXT_EMBEDDINGS_FILE
from .embeddings import embed_images, embed_texts, l2_normalize
from .model import DualProjectionModel
from .text_utils import prefix_search_query


@dataclass
class RetrievalArtifacts:
    metadata: pd.DataFrame
    text_embeddings: torch.Tensor
    image_embeddings: torch.Tensor
    model: DualProjectionModel
    joint_text_embeddings: torch.Tensor | None = None
    joint_image_embeddings: torch.Tensor | None = None


def _build_index(vectors: np.ndarray):
    normalized = l2_normalize(vectors.astype(np.float32))
    if faiss is not None:
        index = faiss.IndexFlatIP(normalized.shape[1])
        index.add(normalized)
        return index, normalized
    return None, normalized


def _search(index, vectors: np.ndarray, query: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    normalized_query = l2_normalize(query.astype(np.float32))
    k = max(1, min(int(k), int(vectors.shape[0])))
    if index is not None:
        scores, indices = index.search(normalized_query, k)
        return scores[0], indices[0]
    scores = vectors @ normalized_query[0]
    order = np.argsort(-scores)[:k]
    return scores[order], order


def _score_to_percent(score: float) -> float:
    return float(np.clip((score + 1.0) * 50.0, 0.0, 100.0))


def _format_results(metadata: pd.DataFrame, indices: np.ndarray, scores: np.ndarray) -> pd.DataFrame:
    rows = metadata.iloc[list(indices)].copy().reset_index(drop=True)
    rows["score"] = [float(score) for score in scores]
    rows["match_percent"] = [round(_score_to_percent(score), 2) for score in scores]
    return rows


def text_to_image_search(query: str, artifacts: RetrievalArtifacts, k: int = 10) -> pd.DataFrame:
    query_embedding = embed_texts([prefix_search_query(query)])
    with torch.no_grad():
        projected_query = artifacts.model.text_projection(torch.as_tensor(query_embedding, dtype=torch.float32))
    projected_query = l2_normalize(projected_query.numpy())
    image_vectors = artifacts.joint_image_embeddings.numpy() if artifacts.joint_image_embeddings is not None else artifacts.image_embeddings.numpy()
    index, vectors = _build_index(image_vectors)
    scores, indices = _search(index, vectors, projected_query, k)
    return _format_results(artifacts.metadata, indices, scores)


def image_to_retrieval_search(image_path: str | Path, artifacts: RetrievalArtifacts, k: int = 10) -> pd.DataFrame:
    query_embedding = embed_images([image_path])
    with torch.no_grad():
        projected_query = artifacts.model.image_projection(torch.as_tensor(query_embedding, dtype=torch.float32))
    projected_query = l2_normalize(projected_query.numpy())
    text_vectors = artifacts.joint_text_embeddings.numpy() if artifacts.joint_text_embeddings is not None else artifacts.text_embeddings.numpy()
    index, vectors = _build_index(text_vectors)
    scores, indices = _search(index, vectors, projected_query, k)
    return _format_results(artifacts.metadata, indices, scores)


def load_retrieval_artifacts(metadata: pd.DataFrame, text_embeddings: torch.Tensor, image_embeddings: torch.Tensor, model: DualProjectionModel) -> RetrievalArtifacts:
    joint_text = torch.load(JOINT_TEXT_EMBEDDINGS_FILE, map_location="cpu") if JOINT_TEXT_EMBEDDINGS_FILE.exists() else None
    joint_image = torch.load(JOINT_IMAGE_EMBEDDINGS_FILE, map_location="cpu") if JOINT_IMAGE_EMBEDDINGS_FILE.exists() else None
    return RetrievalArtifacts(
        metadata=metadata,
        text_embeddings=text_embeddings,
        image_embeddings=image_embeddings,
        model=model,
        joint_text_embeddings=joint_text,
        joint_image_embeddings=joint_image,
    )
