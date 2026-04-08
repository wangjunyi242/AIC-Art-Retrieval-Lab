from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import pandas as pd
import requests
from PIL import Image

from .config import AIC_USER_AGENT, IIIF_SIZE, IMAGE_MANIFEST_FILE, IMAGES_DIR


def build_iiif_url(iiif_base_url: str, image_id: str, size: int = IIIF_SIZE) -> str:
    return f"{iiif_base_url.rstrip('/')}/{image_id}/full/{size},/0/default.jpg"


def _session() -> requests.Session:
    session = requests.Session()
    session.headers.update({"AIC-User-Agent": AIC_USER_AGENT})
    return session


def download_artwork_images(
    dataframe: pd.DataFrame,
    iiif_base_url: str,
    max_images: int | None = None,
    sleep_seconds: float = 1.0,
) -> pd.DataFrame:
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    subset = dataframe.copy().reset_index(drop=True)
    if max_images is not None:
        subset = subset.head(int(max_images))

    with _session() as session:
        for row in subset.itertuples(index=False):
            image_id = getattr(row, "image_id", None)
            if not image_id:
                records.append({"id": getattr(row, "id", None), "image_id": None, "success": False, "error": "missing image_id"})
                continue

            image_url = build_iiif_url(iiif_base_url, str(image_id))
            image_path = IMAGES_DIR / f"{image_id}.jpg"
            if image_path.exists():
                records.append({"id": getattr(row, "id", None), "image_id": image_id, "image_path": str(image_path), "image_url": image_url, "success": True, "error": None})
                continue

            try:
                response = session.get(image_url, timeout=45)
                response.raise_for_status()
                image_path.write_bytes(response.content)
                with Image.open(image_path) as image:
                    image.convert("RGB").save(image_path, format="JPEG", quality=92)
                records.append({"id": getattr(row, "id", None), "image_id": image_id, "image_path": str(image_path), "image_url": image_url, "success": True, "error": None})
            except Exception as exc:  # noqa: BLE001
                records.append({"id": getattr(row, "id", None), "image_id": image_id, "image_path": None, "image_url": image_url, "success": False, "error": str(exc)})
            time.sleep(max(0.0, float(sleep_seconds)))

    manifest = pd.DataFrame(records)
    manifest.to_parquet(IMAGE_MANIFEST_FILE, index=False)
    return manifest


def load_image_manifest() -> pd.DataFrame:
    if not IMAGE_MANIFEST_FILE.exists():
        raise FileNotFoundError("Image manifest not found. Run image download first.")
    return pd.read_parquet(IMAGE_MANIFEST_FILE)
