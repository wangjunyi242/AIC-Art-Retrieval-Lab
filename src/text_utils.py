from __future__ import annotations

from typing import Any


def _as_text(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, float) and value != value:
        return None
    if isinstance(value, str):
        cleaned = value.strip()
        return cleaned or None
    if isinstance(value, (list, tuple, set)):
        items = [str(item).strip() for item in value if item is not None and str(item).strip()]
        return ", ".join(items) if items else None
    text = str(value).strip()
    if not text or text.lower() == "nan":
        return None
    return text


def serialize_artwork_record(record: dict[str, Any]) -> str:
    pieces: list[str] = []

    fields = [
        ("Title", record.get("title")),
        ("Artist", record.get("artist_display") or record.get("artist_title")),
        ("Origin", record.get("place_of_origin")),
        ("Date", record.get("date_display")),
        ("Medium", record.get("medium_display")),
        ("Classification", record.get("classification_title")),
        ("Style", record.get("style_title")),
        ("Department", record.get("department_title")),
        ("Subjects", record.get("subject_titles")),
    ]

    for label, value in fields:
        text = _as_text(value)
        if text:
            pieces.append(f"{label}: {text}")

    return "\n".join(pieces)


def prefix_search_document(text: str) -> str:
    cleaned = text.strip()
    if cleaned:
        return f"search_document: {cleaned}"
    return "search_document:"


def prefix_search_query(text: str) -> str:
    cleaned = text.strip()
    if cleaned:
        return f"search_query: {cleaned}"
    return "search_query:"
