from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import torch

from src.aic_api import load_artworks_dataframe
from src.config import IMAGE_EMBEDDINGS_FILE, IMAGES_DIR, TEXT_EMBEDDINGS_FILE, ensure_directories
from src.embeddings import embed_images, embed_texts
from src.image_utils import load_image_manifest
from src.text_utils import prefix_search_document
from src.train import TrainingConfig, load_recall_metrics, load_training_history, train_projection_heads


ensure_directories()
st.title("Training Config")
st.caption("Compute base embeddings once, then retrain only the lightweight projection heads.")

try:
    dataframe = load_artworks_dataframe()
except Exception as exc:  # noqa: BLE001
    st.warning(f"No processed metadata found yet: {exc}")
    st.stop()

if "stop_training" not in st.session_state:
    st.session_state.stop_training = False


def _compute_base_embeddings() -> tuple[torch.Tensor, torch.Tensor]:
    text_inputs = [prefix_search_document(text) for text in dataframe["text_document"].fillna("").tolist()]
    text_embeddings = torch.as_tensor(embed_texts(text_inputs, batch_size=32), dtype=torch.float32)
    image_paths = [IMAGES_DIR / f"{image_id}.jpg" for image_id in dataframe["image_id"].tolist()]
    image_embeddings = torch.as_tensor(embed_images(image_paths, batch_size=16), dtype=torch.float32)
    torch.save(text_embeddings, TEXT_EMBEDDINGS_FILE)
    torch.save(image_embeddings, IMAGE_EMBEDDINGS_FILE)
    return text_embeddings, image_embeddings


left, right = st.columns([0.38, 0.62])

with left:
    st.subheader("Controls")
    learning_rate = st.slider("Learning rate", 1e-5, 5e-3, 1e-3, format="%.5f")
    batch_size = st.select_slider("Batch size", options=[32, 64, 128, 256], value=128)
    joint_dim = st.select_slider("Joint dimension", options=[128, 256, 512], value=256)
    max_epochs = st.slider("Max epochs", 1, 20, 8)
    temperature = st.slider("Temperature", 0.01, 0.2, 0.07, format="%.2f")
    validation_split = st.slider("Validation split", 0.05, 0.25, 0.1, format="%.2f")
    st.divider()
    st.write(f"Dataset size: {len(dataframe):,}")
    st.write(f"Train/val split: {int(len(dataframe) * (1 - validation_split)):,} / {int(len(dataframe) * validation_split):,}")
    st.write(f"Base text embeddings: {'ready' if TEXT_EMBEDDINGS_FILE.exists() else 'missing'}")
    st.write(f"Base image embeddings: {'ready' if IMAGE_EMBEDDINGS_FILE.exists() else 'missing'}")

    compute_button = st.button("Compute Base Embeddings", use_container_width=True)
    train_button = st.button("Start Training", use_container_width=True, type="primary")
    stop_button = st.button("Stop Training", use_container_width=True)

if stop_button:
    st.session_state.stop_training = True

if compute_button:
    with st.spinner("Computing base embeddings..."):
        _compute_base_embeddings()
    st.success("Base embeddings saved.")

try:
    text_embeddings = torch.load(TEXT_EMBEDDINGS_FILE, map_location="cpu")
    image_embeddings = torch.load(IMAGE_EMBEDDINGS_FILE, map_location="cpu")
except Exception:
    text_embeddings = image_embeddings = None

with right:
    st.subheader("Training Status")
    history_placeholder = st.empty()
    metrics_placeholder = st.empty()

    existing_history = load_training_history()
    if existing_history:
        history_frame = pd.DataFrame(existing_history)
        history_placeholder.line_chart(history_frame.set_index("epoch")[["train_loss", "val_loss"]])
    else:
        history_placeholder.info("No training history yet.")

    existing_metrics = load_recall_metrics()
    if existing_metrics:
        metrics_placeholder.json(existing_metrics)

if train_button:
    if text_embeddings is None or image_embeddings is None:
        st.error("Compute base embeddings first.")
        st.stop()

    st.session_state.stop_training = False
    progress_bar = st.progress(0)
    chart_area = st.empty()
    metric_area = st.empty()
    collected_history: list[dict[str, float]] = []

    def on_epoch(epoch_record: dict[str, float]) -> None:
        collected_history.append(epoch_record)
        progress_bar.progress(min(1.0, epoch_record["epoch"] / max_epochs))
        history_frame = pd.DataFrame(collected_history)
        chart_area.line_chart(history_frame.set_index("epoch")[["train_loss", "val_loss"]])

    def should_stop() -> bool:
        return bool(st.session_state.stop_training)

    config = TrainingConfig(
        learning_rate=learning_rate,
        batch_size=batch_size,
        joint_dim=joint_dim,
        max_epochs=max_epochs,
        temperature=temperature,
        validation_split=validation_split,
    )
    with st.spinner("Training projection heads..."):
        _, history, metrics = train_projection_heads(text_embeddings, image_embeddings, config, progress_callback=on_epoch, stop_callback=should_stop)
    metric_area.json(metrics)
    st.success(f"Finished training for {len(history)} epochs.")
