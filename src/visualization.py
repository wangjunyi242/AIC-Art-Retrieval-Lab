from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd
import plotly.express as px
from sklearn.decomposition import PCA

try:
    import umap  # type: ignore
except Exception:  # noqa: BLE001
    umap = None


def reduce_embeddings(vectors: np.ndarray, method: Literal["pca", "umap"] = "pca", random_state: int = 42) -> np.ndarray:
    if vectors.shape[0] < 2:
        return np.zeros((vectors.shape[0], 2), dtype=np.float32)
    if method == "umap" and umap is not None and vectors.shape[0] > 10:
        reducer = umap.UMAP(n_components=2, random_state=random_state, n_neighbors=min(15, max(2, vectors.shape[0] - 1)))
        return reducer.fit_transform(vectors)
    return PCA(n_components=2, random_state=random_state).fit_transform(vectors)


def build_embedding_frame(metadata: pd.DataFrame, joint_vectors: np.ndarray, method: Literal["pca", "umap"] = "pca") -> pd.DataFrame:
    coords = reduce_embeddings(joint_vectors, method=method)
    frame = metadata.reset_index(drop=True).copy()
    frame["x"] = coords[:, 0]
    frame["y"] = coords[:, 1]
    frame["label"] = frame.apply(lambda row: f"{row.get('title', 'Untitled')} · {row.get('artist_title') or row.get('artist_display') or 'Unknown'}", axis=1)
    return frame


def plot_embedding_scatter(frame: pd.DataFrame, color_by: str = "classification_title"):
    color_column = color_by if color_by in frame.columns else None
    figure = px.scatter(
        frame,
        x="x",
        y="y",
        color=color_column,
        hover_name="title" if "title" in frame.columns else None,
        hover_data=[col for col in ["artist_title", "artist_display", "date_display", "place_of_origin", "medium_display"] if col in frame.columns],
        opacity=0.82,
    )
    figure.update_traces(marker={"size": 10, "line": {"width": 0.5, "color": "rgba(255,255,255,0.35)"}})
    figure.update_layout(
        margin=dict(l=10, r=10, t=20, b=10),
        template="plotly_dark",
        height=640,
        legend_title_text=color_column,
    )
    return figure
