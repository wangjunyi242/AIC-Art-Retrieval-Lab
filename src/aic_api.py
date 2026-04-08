from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import pandas as pd
import requests

from .config import (
    AIC_API_BASE,
    AIC_USER_AGENT,
    API_PAGE_SIZE,
    ARTWORKS_PARQUET,
    DEFAULT_DATASET_SIZE,
    MAX_DATASET_SIZE,
    RAW_CACHE_FILE,
    RAW_JSON_DIR,
    RAW_IIIF_FILE,
)
from .text_utils import serialize_artwork_record


ARTWORK_FIELDS = [
    "id",
    "title",
    "artist_display",
    "artist_title",
    "date_display",
    "place_of_origin",
    "medium_display",
    "classification_title",
    "style_title",
    "subject_titles",
    "department_title",
    "image_id",
    "thumbnail",
    "is_public_domain",
]


def _session() -> requests.Session:
    session = requests.Session()
    session.headers.update({"AIC-User-Agent": AIC_USER_AGENT})
    return session


def _page_cache_path(page: int) -> Path:
    return RAW_JSON_DIR / f"artworks_page_{page}.json"


def _fetch_json(url: str, params: dict[str, Any] | None = None, timeout: int = 30) -> dict[str, Any]:
    with _session() as session:
        response = session.get(url, params=params, timeout=timeout)
        response.raise_for_status()
        return response.json()


def _extract_rows(page_payload: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for record in page_payload.get("data", []):
        if not record.get("image_id"):
            continue
        rows.append(record)
    return rows


def load_or_fetch_artworks(
    target_count: int = DEFAULT_DATASET_SIZE,
    public_domain_only: bool = True,
    refresh_cache: bool = False,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    target_count = max(1, min(int(target_count), MAX_DATASET_SIZE))
    RAW_JSON_DIR.mkdir(parents=True, exist_ok=True)

    if ARTWORKS_PARQUET.exists() and not refresh_cache:
        cached = pd.read_parquet(ARTWORKS_PARQUET)
        cached_public_domain_only = bool(cached.get("is_public_domain", pd.Series(dtype=bool)).fillna(False).all()) if "is_public_domain" in cached.columns else False
        if len(cached) >= target_count and cached_public_domain_only == public_domain_only:
            metadata = {
                "source": "cache",
                "rows": int(len(cached)),
                "public_domain_only": public_domain_only,
            }
            return cached.head(target_count).reset_index(drop=True), metadata

    collected: list[dict[str, Any]] = []
    page = 1
    iiif_base_url = None

    while len(collected) < target_count:
        cache_path = _page_cache_path(page)
        if cache_path.exists() and not refresh_cache:
            payload = json.loads(cache_path.read_text())
        else:
            params = {"page": page, "limit": API_PAGE_SIZE, "fields": ",".join(ARTWORK_FIELDS)}
            payload = _fetch_json(f"{AIC_API_BASE}/artworks", params=params)
            cache_path.write_text(json.dumps(payload, indent=2))
            time.sleep(0.25)

        if page == 1 and not iiif_base_url:
            first_id = next((row.get("id") for row in payload.get("data", []) if row.get("image_id")), None)
            if first_id is not None:
                detail = _fetch_json(f"{AIC_API_BASE}/artworks/{first_id}", params={"fields": "id,image_id"})
                iiif_base_url = detail.get("config", {}).get("iiif_url")
                if iiif_base_url:
                    RAW_IIIF_FILE.write_text(json.dumps({"iiif_url": iiif_base_url}, indent=2))

        rows = _extract_rows(payload)
        if public_domain_only:
            rows = [row for row in rows if row.get("is_public_domain") is True]
        collected.extend(rows)

        pagination = payload.get("pagination", {})
        current_page = int(pagination.get("current_page") or page)
        total_pages = int(pagination.get("total_pages") or current_page)
        if current_page >= total_pages:
            break
        page += 1

    collected = collected[:target_count]
    dataframe = pd.DataFrame(collected)
    if dataframe.empty:
        raise RuntimeError("No artworks were returned from the AIC API.")

    dataframe["text_document"] = dataframe.apply(lambda row: serialize_artwork_record(row.to_dict()), axis=1)
    dataframe["source"] = "AIC API"
    dataframe["public_domain_only"] = bool(public_domain_only)
    dataframe.to_parquet(ARTWORKS_PARQUET, index=False)

    metadata = {
        "source": "api",
        "rows": int(len(dataframe)),
        "public_domain_only": public_domain_only,
        "iiif_url": iiif_base_url,
    }
    RAW_CACHE_FILE.write_text(json.dumps(metadata, indent=2))
    return dataframe.reset_index(drop=True), metadata


def load_artworks_dataframe() -> pd.DataFrame:
    if not ARTWORKS_PARQUET.exists():
        raise FileNotFoundError("Processed AIC artwork data is missing. Run ingestion first.")
    return pd.read_parquet(ARTWORKS_PARQUET)


def load_iiif_base_url() -> str:
    if RAW_IIIF_FILE.exists():
        return json.loads(RAW_IIIF_FILE.read_text()).get("iiif_url", "https://www.artic.edu/iiif/2")
    return "https://www.artic.edu/iiif/2"
