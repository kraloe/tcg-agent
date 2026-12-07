from __future__ import annotations

import argparse

from src.config import load_settings
from src.games import get_game_profile
from src.ingestion.chunker import load_and_chunk_all
from src.ingestion.mtg_chunker import load_and_chunk_mtg_all
from src.ingestion.onepiece_chunker import load_and_chunk_onepiece_all
from src.ingestion.pokemon_chunker import load_and_chunk_pokemon_all
from src.retrieval.vectorstore import build_vectorstore


def _build_for_game(game_id: str, reset: bool) -> None:
    settings = load_settings()
    if not settings.openai_api_key:
        raise SystemExit(
            "OPENAI_API_KEY가 설정되지 않았습니다. .env 파일을 생성하거나 환경 변수를 설정해 주세요."
        )

    profile = get_game_profile(game_id)
    raw_dir = profile.resolve_raw_dir(settings)
    collection_name = profile.resolve_collection_name(settings)
    if profile.game_id == "mtg":
        documents, stats = load_and_chunk_mtg_all(raw_dir)
    elif profile.game_id == "pokemon":
        documents, stats = load_and_chunk_pokemon_all(raw_dir)
    elif profile.game_id == "onepiece":
        documents, stats = load_and_chunk_onepiece_all(raw_dir)
    else:
        documents, stats = load_and_chunk_all(raw_dir)

    build_vectorstore(
        documents=documents,
        persist_dir=settings.chroma_persist_dir,
        api_key=settings.openai_api_key,
        embedding_model=settings.embedding_model,
        collection_name=collection_name,
        reset=reset,
    )
    print(
        f"[{profile.game_id}] Indexed {stats['total_chunks']} chunks "
        f"(seed cards: {stats['seed_cards']}, API cards: {stats['api_cards_added']}, rulings: {stats['total_rulings']}) "
        f"into {settings.chroma_persist_dir} / {collection_name}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Chunk isolated TCG seed/API data and build ChromaDB index.")
    parser.add_argument(
        "--game",
        choices=["yugioh", "mtg", "pokemon", "onepiece", "all"],
        default="yugioh",
        help="Target TCG knowledge base to build.",
    )
    parser.add_argument("--no-reset", action="store_true", help="Append to existing Chroma collection instead of resetting.")
    args = parser.parse_args()

    targets = ["yugioh", "mtg", "pokemon", "onepiece"] if args.game == "all" else [args.game]
    for target in targets:
        _build_for_game(target, reset=not args.no_reset)


if __name__ == "__main__":
    main()
