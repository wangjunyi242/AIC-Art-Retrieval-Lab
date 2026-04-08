# AIC Art Retrieval Lab

AIC Art Retrieval Lab is a student-friendly cross-modal retrieval app built around the Art Institute of Chicago API. It keeps the professor demo's spirit, but the stack is intentionally simpler: Streamlit for the UI, an offline local pipeline, frozen base encoders, and lightweight projection heads trained with a symmetric contrastive loss.

## What it does

- Ingests a moderate AIC artwork subset, defaulting to 1,500 records
- Downloads matching artwork images through the AIC IIIF image URLs
- Computes base text embeddings with `nomic-ai/nomic-embed-text-v1.5`
- Computes base image embeddings with `facebook/dinov2-small`
- Trains small projection layers into a shared latent space
- Supports text-to-image retrieval
- Supports image-to-text and image-to-image style retrieval
- Provides an embedding explorer and training dashboard

## Why this is simpler

- Streamlit only, no React or FastAPI
- No WebSockets or server orchestration
- No remote deployment assumptions
- No giant FAISS tuning beyond a simple `IndexFlatIP` fallback
- No geocoding or extra pipeline stages that are not essential for the lab

## Data source

This project uses the official AIC API:

- `https://api.artic.edu/api/v1/artworks`
- `fields=` is used to request only the columns we need
- `page` and `limit` are used for pagination
- Only artworks with an `image_id` are kept
- Public-domain filtering is enabled by default for a safer classroom workflow

The AIC docs recommend caching API responses, using compact field lists, and keeping image downloads polite and serial. This project follows that guidance.

## Project layout

- `app.py` - main Streamlit entry point
- `pages/1_Data_Source.py` - ingestion, preview, diagnostics
- `pages/2_Training_Config.py` - embedding extraction and training controls
- `pages/3_Retrieval.py` - text and image retrieval
- `pages/4_Embedding_Explorer.py` - PCA/UMAP view of the joint space
- `src/aic_api.py` - AIC pagination and metadata ingestion
- `src/image_utils.py` - IIIF URL construction and image downloading
- `src/text_utils.py` - text serialization helpers
- `src/embeddings.py` - base embedding extraction
- `src/dataset.py` - split helpers and tensor bundle loading
- `src/model.py` - projection heads and contrastive loss
- `src/train.py` - training loop and metrics
- `src/retrieval.py` - similarity search helpers
- `src/visualization.py` - PCA/UMAP plotting utilities
- `src/config.py` - paths and constants
- `pipeline.py` - command-line pipeline wrapper

## Setup

Create a virtual environment and install dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Pipeline

### 1. Ingest metadata

```bash
python pipeline.py ingest --target-count 1500
```

### 2. Download images

```bash
python pipeline.py download --sleep-seconds 1
```

### 3. Compute base embeddings

```bash
python pipeline.py embed
```

### 4. Train projection heads

```bash
python pipeline.py train --max-epochs 8 --joint-dim 256
```

## Launch the app

```bash
streamlit run app.py
```

## Files written by the pipeline

- `data/raw/` - cached API pages and IIIF metadata
- `data/images/` - downloaded artwork images
- `data/processed/artworks.parquet` - cleaned metadata table
- `data/processed/image_manifest.parquet` - image download manifest
- `data/processed/text_unprojected.pt` - base text embeddings
- `data/processed/image_unprojected.pt` - base image embeddings
- `data/models/projection_heads.pt` - trained projection heads

## Notes

- The base encoders are frozen.
- Only the small projection layers are trained.
- Retrieval uses a simple cosine-style inner-product search.
- If FAISS is available, it is used automatically; otherwise the app falls back to NumPy.
