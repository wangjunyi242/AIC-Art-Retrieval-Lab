from __future__ import annotations

import streamlit as st

from src.config import ARTWORKS_PARQUET, IMAGE_EMBEDDINGS_FILE, IMAGE_MANIFEST_FILE, IMAGES_DIR, MODEL_WEIGHTS_FILE, TEXT_EMBEDDINGS_FILE, ensure_directories


def _inject_style() -> None:
    st.markdown(
        """
        <style>
        [data-testid="stAppViewContainer"] {
            background: radial-gradient(circle at top, #1c1b24 0%, #101014 40%, #09090d 100%);
            color: #f5f0e8;
        }
        [data-testid="stAppViewContainer"] h1,
        [data-testid="stAppViewContainer"] h2,
        [data-testid="stAppViewContainer"] h3,
        [data-testid="stAppViewContainer"] h4,
        [data-testid="stAppViewContainer"] p,
        [data-testid="stAppViewContainer"] label,
        [data-testid="stAppViewContainer"] .stMarkdown {
            color: #f5f0e8 !important;
        }
        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #171821 0%, #101218 100%);
            border-right: 1px solid rgba(255, 255, 255, 0.08);
        }
        [data-testid="stSidebar"] *,
        [data-testid="stSidebarNav"] * {
            color: #f5f0e8 !important;
            opacity: 1 !important;
        }
        [data-testid="stSidebarNav"] a {
            border-radius: 12px;
            padding: 0.4rem 0.6rem;
            margin: 0.1rem 0;
        }
        [data-testid="stSidebarNav"] a:hover,
        [data-testid="stSidebarNav"] a[aria-current="page"] {
            background: rgba(255, 255, 255, 0.08) !important;
        }
        [data-testid="stButton"] button,
        [data-testid="stDownloadButton"] button {
            background: linear-gradient(135deg, #f5d48b 0%, #d9a84f 100%) !important;
            color: #111318 !important;
            border: none !important;
            border-radius: 999px !important;
            font-weight: 700 !important;
        }
        [data-testid="stButton"] button:hover,
        [data-testid="stDownloadButton"] button:hover {
            filter: brightness(1.05);
            transform: translateY(-1px);
        }
        [data-testid="stTextInput"] input,
        [data-testid="stTextArea"] textarea,
        [data-testid="stSelectbox"] [role="combobox"],
        [data-testid="stMultiSelect"] [role="combobox"] {
            background: rgba(255, 255, 255, 0.06) !important;
            color: #f5f0e8 !important;
            border: 1px solid rgba(255, 255, 255, 0.12) !important;
        }
        [data-testid="stSlider"] {
            padding-top: 0.3rem;
        }
        .hero {
            padding: 2.5rem;
            border: 1px solid rgba(255,255,255,0.08);
            background: linear-gradient(135deg, rgba(255,255,255,0.06), rgba(255,255,255,0.02));
            border-radius: 24px;
            box-shadow: 0 24px 80px rgba(0,0,0,0.35);
            margin-bottom: 1.4rem;
        }
        .metric-card {
            padding: 1rem 1.1rem;
            min-height: 118px;
            display: flex;
            flex-direction: column;
            justify-content: center;
            border-radius: 18px;
            background: rgba(255,255,255,0.05);
            border: 1px solid rgba(255,255,255,0.06);
            box-shadow: inset 0 1px 0 rgba(255,255,255,0.06);
        }
        .metric-card strong {
            display: block;
            margin-bottom: 0.35rem;
            font-size: 1.05rem;
        }
        .status-block {
            margin-bottom: 1.1rem;
        }
        .small-note { color: rgba(245,240,232,0.7); font-size: 0.92rem; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _status_line(label: str, exists: bool) -> str:
    return f"{'Ready' if exists else 'Missing'} · {label}"


ensure_directories()
st.set_page_config(page_title="AIC Art Retrieval Lab", page_icon="🎨", layout="wide")
_inject_style()

st.markdown(
    """
    <div class="hero">
        <h1>AIC Art Retrieval Lab</h1>
        <p>A smaller, student-friendly cross-modal retrieval lab built around the Art Institute of Chicago API.</p>
        <p class="small-note">Use the pages in the sidebar to ingest data, download images, train projection heads, and explore retrieval results locally.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

col1, col2, col3, col4 = st.columns(4, gap="large")
col1.markdown(f"<div class='metric-card status-block'><strong>Metadata</strong>{_status_line('artworks.parquet', ARTWORKS_PARQUET.exists())}</div>", unsafe_allow_html=True)
col2.markdown(f"<div class='metric-card status-block'><strong>Images</strong>{_status_line('downloaded artwork images', any(IMAGES_DIR.glob('*.jpg')))}</div>", unsafe_allow_html=True)
col3.markdown(f"<div class='metric-card status-block'><strong>Embeddings</strong>{_status_line('text/image tensors', TEXT_EMBEDDINGS_FILE.exists() and IMAGE_EMBEDDINGS_FILE.exists())}</div>", unsafe_allow_html=True)
col4.markdown(f"<div class='metric-card status-block'><strong>Model</strong>{_status_line('projection heads', MODEL_WEIGHTS_FILE.exists())}</div>", unsafe_allow_html=True)

st.write(" ")
st.info("If you are starting from scratch, go to the Data Source page first, then Download Images, then Embeddings / Training.")

if IMAGE_MANIFEST_FILE.exists():
    st.caption(f"Image manifest: {IMAGE_MANIFEST_FILE}")
