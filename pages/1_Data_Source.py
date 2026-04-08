from __future__ import annotations

from pathlib import Path

import streamlit as st

from src.aic_api import load_artworks_dataframe, load_or_fetch_artworks
from src.config import DEFAULT_DATASET_SIZE, IMAGES_DIR, ensure_directories
from src.image_utils import load_image_manifest


ensure_directories()
st.title("Data Source")
st.caption("Ingest a moderate AIC artwork subset, preview the metadata, and inspect download diagnostics.")

with st.sidebar:
    st.header("Ingestion")
    target_count = st.slider("Target artworks", 300, 3000, DEFAULT_DATASET_SIZE, step=100)
    public_domain_only = st.checkbox("Public domain only", value=True)
    refresh_cache = st.checkbox("Refresh cached API pages", value=False)
    ingest_button = st.button("Fetch / Refresh Metadata", use_container_width=True)

if ingest_button:
    dataframe, metadata = load_or_fetch_artworks(target_count=target_count, public_domain_only=public_domain_only, refresh_cache=refresh_cache)
    st.success(f"Loaded {len(dataframe)} artworks")
    st.json(metadata)

try:
    dataframe = load_artworks_dataframe()
except Exception as exc:  # noqa: BLE001
    st.warning(f"No processed metadata found yet: {exc}")
    st.stop()

try:
    manifest = load_image_manifest()
except Exception:
    manifest = None

count_col1, count_col2, count_col3, count_col4 = st.columns(4)
count_col1.metric("Artworks", f"{len(dataframe):,}")
count_col2.metric("Has image_id", f"{int(dataframe['image_id'].notna().sum()):,}")
count_col3.metric("Public domain", f"{int(dataframe['is_public_domain'].fillna(False).sum()):,}" if "is_public_domain" in dataframe.columns else "n/a")
count_col4.metric("Downloaded images", f"{int(manifest['success'].sum()):,}" if manifest is not None and not manifest.empty else "0")

preview_columns = [col for col in ["id", "title", "artist_display", "date_display", "place_of_origin", "medium_display", "classification_title", "style_title", "subject_titles", "image_id"] if col in dataframe.columns]
st.subheader("Metadata Preview")
st.dataframe(dataframe[preview_columns].head(25), use_container_width=True)

if manifest is not None and not manifest.empty:
    st.subheader("Image Download Diagnostics")
    st.dataframe(manifest.head(25), use_container_width=True)

sample_rows = dataframe.dropna(subset=["image_id"]).head(6)
if not sample_rows.empty:
    st.subheader("Sample Images")
    grid = st.columns(3)
    for index, (_, row) in enumerate(sample_rows.iterrows()):
        with grid[index % 3]:
            image_path = IMAGES_DIR / f"{row['image_id']}.jpg"
            if image_path.exists():
                st.image(str(image_path), caption=row.get("title", "Untitled"), use_container_width=True)
            else:
                st.info(f"Missing image file for {row.get('title', 'Untitled')}")
            st.caption(row.get("artist_display") or row.get("artist_title") or "Unknown")
