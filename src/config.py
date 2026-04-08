from __future__ import annotations

from pathlib import Path


BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
IMAGES_DIR = DATA_DIR / "images"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = DATA_DIR / "models"

RAW_CACHE_FILE = RAW_DIR / "artworks_cache.json"
RAW_JSON_DIR = RAW_DIR / "api_pages"
RAW_IIIF_FILE = RAW_DIR / "iiif_config.json"
ARTWORKS_PARQUET = PROCESSED_DIR / "artworks.parquet"
IMAGE_MANIFEST_FILE = PROCESSED_DIR / "image_manifest.parquet"
TEXT_EMBEDDINGS_FILE = PROCESSED_DIR / "text_unprojected.pt"
IMAGE_EMBEDDINGS_FILE = PROCESSED_DIR / "image_unprojected.pt"
JOINT_TEXT_EMBEDDINGS_FILE = PROCESSED_DIR / "text_projected.pt"
JOINT_IMAGE_EMBEDDINGS_FILE = PROCESSED_DIR / "image_projected.pt"
TRAINING_HISTORY_FILE = PROCESSED_DIR / "training_history.json"
TRAINING_CONFIG_FILE = PROCESSED_DIR / "training_config.json"
RECALL_METRICS_FILE = PROCESSED_DIR / "retrieval_metrics.json"
MODEL_WEIGHTS_FILE = MODELS_DIR / "projection_heads.pt"
EMBEDDINGS_EXPLORER_FILE = PROCESSED_DIR / "embedding_explorer.parquet"

AIC_API_BASE = "https://api.artic.edu/api/v1"
AIC_USER_AGENT = "AIC Art Retrieval Lab (student project)"
DEFAULT_DATASET_SIZE = 300
MAX_DATASET_SIZE = 3000
API_PAGE_SIZE = 100
IIIF_SIZE = 843
DEFAULT_TEMPERATURE = 0.07
DEFAULT_JOINT_DIM = 256

TEXT_MODEL_NAME = "nomic-ai/nomic-embed-text-v1.5"
IMAGE_MODEL_NAME = "facebook/dinov2-small"


def ensure_directories() -> None:
    for path in [DATA_DIR, RAW_DIR, RAW_JSON_DIR, IMAGES_DIR, PROCESSED_DIR, MODELS_DIR]:
        path.mkdir(parents=True, exist_ok=True)
