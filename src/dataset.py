from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


def split_indices(size: int, train_ratio: float = 0.8, val_ratio: float = 0.1, seed: int = 42) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if size < 3:
        raise ValueError("Need at least three samples for a train/validation/test split.")
    indices = np.random.default_rng(seed).permutation(size)
    train_end = max(1, int(size * train_ratio))
    val_end = max(train_end + 1, int(size * (train_ratio + val_ratio)))
    train_indices = indices[:train_end]
    val_indices = indices[train_end:val_end]
    test_indices = indices[val_end:]
    if len(val_indices) == 0:
        val_indices = train_indices[:1]
    if len(test_indices) == 0:
        test_indices = val_indices[:1]
    return train_indices, val_indices, test_indices


@dataclass
class ArtworkTensorBundle:
    metadata: pd.DataFrame
    text_embeddings: torch.Tensor
    image_embeddings: torch.Tensor


class ArtworkPairDataset(Dataset[dict[str, torch.Tensor]]):
    def __init__(self, text_embeddings: np.ndarray | torch.Tensor, image_embeddings: np.ndarray | torch.Tensor):
        self.text_embeddings = torch.as_tensor(text_embeddings, dtype=torch.float32)
        self.image_embeddings = torch.as_tensor(image_embeddings, dtype=torch.float32)

    def __len__(self) -> int:
        return self.text_embeddings.shape[0]

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        return {
            "text": self.text_embeddings[index],
            "image": self.image_embeddings[index],
        }


def load_bundle(metadata_path: str, text_path: str, image_path: str) -> ArtworkTensorBundle:
    metadata = pd.read_parquet(metadata_path)
    text_embeddings = torch.load(text_path, map_location="cpu")
    image_embeddings = torch.load(image_path, map_location="cpu")
    return ArtworkTensorBundle(metadata=metadata, text_embeddings=text_embeddings, image_embeddings=image_embeddings)
