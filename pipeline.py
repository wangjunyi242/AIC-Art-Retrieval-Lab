from __future__ import annotations

import argparse
from pathlib import Path

import torch

from src.aic_api import load_artworks_dataframe, load_or_fetch_artworks, load_iiif_base_url
from src.config import ARTWORKS_PARQUET, DEFAULT_DATASET_SIZE, IMAGE_EMBEDDINGS_FILE, IMAGES_DIR, TEXT_EMBEDDINGS_FILE, ensure_directories
from src.embeddings import embed_images, embed_texts
from src.image_utils import download_artwork_images
from src.text_utils import prefix_search_document
from src.train import TrainingConfig, train_projection_heads


def ingest(args: argparse.Namespace) -> None:
    ensure_directories()
    dataframe, metadata = load_or_fetch_artworks(
        target_count=args.target_count,
        public_domain_only=not args.include_non_public_domain,
        refresh_cache=args.refresh_cache,
    )
    print(f"Saved {len(dataframe)} artworks to {ARTWORKS_PARQUET}")
    print(metadata)


def download(args: argparse.Namespace) -> None:
    ensure_directories()
    dataframe = load_artworks_dataframe()
    iiif_url = load_iiif_base_url()
    manifest = download_artwork_images(dataframe, iiif_url, max_images=args.max_images, sleep_seconds=args.sleep_seconds)
    print(manifest["success"].value_counts(dropna=False).to_dict())


def embed(args: argparse.Namespace) -> None:
    ensure_directories()
    dataframe = load_artworks_dataframe()
    text_inputs = [prefix_search_document(text) for text in dataframe["text_document"].fillna("").tolist()]
    text_embeddings = embed_texts(text_inputs, batch_size=args.batch_size)
    image_paths = [IMAGES_DIR / f"{image_id}.jpg" for image_id in dataframe["image_id"].tolist()]
    image_embeddings = embed_images(image_paths, batch_size=args.image_batch_size)
    torch.save(torch.as_tensor(text_embeddings), TEXT_EMBEDDINGS_FILE)
    torch.save(torch.as_tensor(image_embeddings), IMAGE_EMBEDDINGS_FILE)
    print(f"Saved embeddings to {TEXT_EMBEDDINGS_FILE} and {IMAGE_EMBEDDINGS_FILE}")


def train(args: argparse.Namespace) -> None:
    ensure_directories()
    text_embeddings = torch.load(TEXT_EMBEDDINGS_FILE, map_location="cpu")
    image_embeddings = torch.load(IMAGE_EMBEDDINGS_FILE, map_location="cpu")
    config = TrainingConfig(
        learning_rate=args.learning_rate,
        batch_size=args.batch_size,
        joint_dim=args.joint_dim,
        max_epochs=args.max_epochs,
        temperature=args.temperature,
        validation_split=args.validation_split,
    )
    train_projection_heads(text_embeddings, image_embeddings, config)
    print("Training complete.")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="AIC Art Retrieval Lab pipeline")
    subparsers = parser.add_subparsers(dest="command", required=True)

    ingest_parser = subparsers.add_parser("ingest", help="Fetch and cache AIC metadata")
    ingest_parser.add_argument("--target-count", type=int, default=DEFAULT_DATASET_SIZE)
    ingest_parser.add_argument("--include-non-public-domain", action="store_true")
    ingest_parser.add_argument("--refresh-cache", action="store_true")
    ingest_parser.set_defaults(func=ingest)

    download_parser = subparsers.add_parser("download", help="Download artwork images")
    download_parser.add_argument("--max-images", type=int, default=None)
    download_parser.add_argument("--sleep-seconds", type=float, default=0.0)
    download_parser.set_defaults(func=download)

    embed_parser = subparsers.add_parser("embed", help="Compute base text and image embeddings")
    embed_parser.add_argument("--batch-size", type=int, default=32)
    embed_parser.add_argument("--image-batch-size", type=int, default=16)
    embed_parser.set_defaults(func=embed)

    train_parser = subparsers.add_parser("train", help="Train projection heads")
    train_parser.add_argument("--learning-rate", type=float, default=1e-3)
    train_parser.add_argument("--batch-size", type=int, default=128)
    train_parser.add_argument("--joint-dim", type=int, default=256)
    train_parser.add_argument("--max-epochs", type=int, default=20)
    train_parser.add_argument("--temperature", type=float, default=0.07)
    train_parser.add_argument("--validation-split", type=float, default=0.1)
    train_parser.set_defaults(func=train)

    return parser


def main() -> None:
    ensure_directories()
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
