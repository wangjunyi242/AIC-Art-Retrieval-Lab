from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F


class ProjectionHead(nn.Module):
    def __init__(self, input_dim: int, output_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, output_dim),
            nn.GELU(),
            nn.LayerNorm(output_dim),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.net(inputs)


class DualProjectionModel(nn.Module):
    def __init__(self, text_dim: int, image_dim: int, joint_dim: int):
        super().__init__()
        self.text_projection = ProjectionHead(text_dim, joint_dim)
        self.image_projection = ProjectionHead(image_dim, joint_dim)

    def forward(self, text_embeddings: torch.Tensor, image_embeddings: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        text_vectors = F.normalize(self.text_projection(text_embeddings), dim=-1)
        image_vectors = F.normalize(self.image_projection(image_embeddings), dim=-1)
        return text_vectors, image_vectors


def contrastive_loss(text_vectors: torch.Tensor, image_vectors: torch.Tensor, temperature: float = 0.07) -> torch.Tensor:
    logits = text_vectors @ image_vectors.t() / max(temperature, 1e-6)
    labels = torch.arange(logits.shape[0], device=logits.device)
    loss_text_to_image = F.cross_entropy(logits, labels)
    loss_image_to_text = F.cross_entropy(logits.t(), labels)
    return 0.5 * (loss_text_to_image + loss_image_to_text)


def project_and_normalize(model: DualProjectionModel, text_embeddings: torch.Tensor, image_embeddings: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    model.eval()
    with torch.no_grad():
        text_vectors, image_vectors = model(text_embeddings, image_embeddings)
    return text_vectors.cpu(), image_vectors.cpu()
