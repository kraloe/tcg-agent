from __future__ import annotations

import argparse

from src.config import load_settings
from src.ingestion.chunker import load_and_chunk_all
from src.retrieval.vectorstore import build_vectorstore


def main() -> None:
    parser = argparse.ArgumentParser(description="Chunk Yu-Gi-Oh! seed/API data and build ChromaDB index.")
    parser.add_argument("--no-reset", action="store_true", help="Append to existing Chroma collection instead of resetting.")
    args = parser.parse_args()

    settings = load_settings()
    if not settings.openai_api_key:
        raise SystemExit(
            "OPENAI_API_KEY가 설정되지 않았습니다. .env 파일을 생성하거나 환경 변수를 설정해 주세요."
        )

    documents, stats = load_and_chunk_all(settings.raw_data_dir)
    build_vectorstore(
        documents=documents,
        persist_dir=settings.chroma_persist_dir,
        api_key=settings.openai_api_key,
        embedding_model=settings.embedding_model,
        collection_name=settings.collection_name,
        reset=not args.no_reset,
    )
    print(
        f"Indexed {stats['total_chunks']} chunks "
        f"(seed cards: {stats['seed_cards']}, API cards: {stats['api_cards_added']}, rulings: {stats['total_rulings']}) "
        f"into {settings.chroma_persist_dir}"
    )


if __name__ == "__main__":
    main()
