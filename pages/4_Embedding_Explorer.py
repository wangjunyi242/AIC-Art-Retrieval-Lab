from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st
import torch

from src.aic_api import load_artworks_dataframe
from src.config import JOINT_IMAGE_EMBEDDINGS_FILE, JOINT_TEXT_EMBEDDINGS_FILE, ensure_directories
from src.visualization import build_embedding_frame, plot_embedding_scatter


ensure_directories()
st.title("Embedding Explorer")
st.caption("Inspect the learned joint space with PCA or UMAP.")

try:
    metadata = load_artworks_dataframe()
except Exception as exc:  # noqa: BLE001
    st.warning(f"No processed metadata found yet: {exc}")
    st.stop()

if not JOINT_IMAGE_EMBEDDINGS_FILE.exists():
    st.warning("Train the projection heads first to create joint embeddings.")
    st.stop()

joint_text = torch.load(JOINT_TEXT_EMBEDDINGS_FILE, map_location="cpu") if JOINT_TEXT_EMBEDDINGS_FILE.exists() else None
joint_image = torch.load(JOINT_IMAGE_EMBEDDINGS_FILE, map_location="cpu")
joint_vectors = joint_image.numpy() if joint_image is not None else joint_text.numpy()

method = st.radio("Projection", ["pca", "umap"], horizontal=True)
color_by = st.selectbox("Color by", [col for col in ["classification_title", "place_of_origin", "department_title", "date_display", "artist_title"] if col in metadata.columns])
frame = build_embedding_frame(metadata, joint_vectors, method=method)

figure = plot_embedding_scatter(frame, color_by=color_by)
st.plotly_chart(figure, use_container_width=True)

selected_index = st.selectbox("Inspect artwork", frame.index.tolist(), format_func=lambda index: frame.loc[index, "label"])
selected_row = frame.loc[selected_index]

detail_col1, detail_col2 = st.columns([0.38, 0.62])
with detail_col1:
    image_path = f"data/images/{selected_row['image_id']}.jpg"
    if selected_row.get("image_id") and pd.notna(selected_row.get("image_id")):
        if Path(image_path).exists():
            st.image(image_path, width="stretch")
        else:
            st.info("No local image available.")
    else:
        st.info("No local image available.")
with detail_col2:
    st.markdown(f"### {selected_row.get('title', 'Untitled')}")
    st.write(selected_row.get("artist_display") or selected_row.get("artist_title") or "Unknown artist")
    st.write(selected_row.get("date_display") or "")
    st.write(selected_row.get("place_of_origin") or "")
    st.write(selected_row.get("medium_display") or "")
    st.write(selected_row.get("classification_title") or "")
    st.write(selected_row.get("style_title") or "")
    st.write(selected_row.get("subject_titles") or "")
