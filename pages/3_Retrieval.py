from __future__ import annotations

import os
import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st
import torch
from PIL import Image

from src.aic_api import load_artworks_dataframe
from src.config import IMAGE_EMBEDDINGS_FILE, JOINT_IMAGE_EMBEDDINGS_FILE, JOINT_TEXT_EMBEDDINGS_FILE, MODEL_WEIGHTS_FILE, TEXT_EMBEDDINGS_FILE, ensure_directories
from src.embeddings import embed_images, embed_texts
from src.model import DualProjectionModel
from src.retrieval import RetrievalArtifacts, image_to_retrieval_search, load_retrieval_artifacts, text_to_image_search
from src.train import load_training_config


ensure_directories()
st.title("Retrieval")
st.caption("Search artworks by text or by uploaded image.")

try:
    metadata = load_artworks_dataframe()
except Exception as exc:  # noqa: BLE001
    st.warning(f"No processed metadata found yet: {exc}")
    st.stop()

if not (MODEL_WEIGHTS_FILE.exists() and TEXT_EMBEDDINGS_FILE.exists() and IMAGE_EMBEDDINGS_FILE.exists() and JOINT_TEXT_EMBEDDINGS_FILE.exists() and JOINT_IMAGE_EMBEDDINGS_FILE.exists()):
    st.warning("Train the projection heads first and compute base embeddings before searching.")
    st.stop()

text_embeddings = torch.load(TEXT_EMBEDDINGS_FILE, map_location="cpu")
image_embeddings = torch.load(IMAGE_EMBEDDINGS_FILE, map_location="cpu")
training_config = load_training_config()
joint_dim = int(training_config.get("joint_dim", 256))
model = DualProjectionModel(text_embeddings.shape[1], image_embeddings.shape[1], joint_dim)
model.load_state_dict(torch.load(MODEL_WEIGHTS_FILE, map_location="cpu"))
artifacts = load_retrieval_artifacts(metadata, text_embeddings, image_embeddings, model)

query_mode = st.radio("Query mode", ["Text to Image", "Image to Text / Image"], horizontal=True)
k = st.slider("Results", 3, 24, 9)

results = None
if query_mode == "Text to Image":
    query = st.text_input("Describe the artwork", placeholder="ancient japanese painting of mountains")
    if st.button("Search text", type="primary"):
        if query.strip():
            results = text_to_image_search(query, artifacts, k=k)
        else:
            st.error("Enter a search query.")
else:
    uploaded_file = st.file_uploader("Upload an artwork image", type=["png", "jpg", "jpeg", "webp"])
    if st.button("Search image", type="primary"):
        if uploaded_file is None:
            st.error("Upload an image first.")
        else:
            temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=Path(uploaded_file.name).suffix or ".jpg")
            temp_file.write(uploaded_file.getbuffer())
            temp_file.flush()
            temp_file.close()
            try:
                results = image_to_retrieval_search(temp_file.name, artifacts, k=k)
                st.image(Image.open(temp_file.name), caption="Query image", width="stretch")
            finally:
                try:
                    os.remove(temp_file.name)
                except OSError:
                    pass

if results is not None:
    st.subheader("Results")
    card_columns = st.columns(3)
    for index, (_, row) in enumerate(results.iterrows()):
        with card_columns[index % 3]:
            image_path = Path("data/images") / f"{row['image_id']}.jpg"
            if image_path.exists():
                st.image(str(image_path), width="stretch")
            else:
                st.info("Image not downloaded locally.")
            st.markdown(f"**{row.get('title', 'Untitled')}**")
            st.caption(row.get("artist_display") or row.get("artist_title") or "Unknown")
            st.write(row.get("medium_display") or row.get("classification_title") or "")
            if row.get("date_display") or row.get("place_of_origin"):
                st.write(" · ".join([str(value) for value in [row.get("date_display"), row.get("place_of_origin")] if value]))
            st.metric("Match", f"{row['match_percent']}%")
