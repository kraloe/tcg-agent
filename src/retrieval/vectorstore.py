from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import chromadb
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings

from src.observability.logging_config import get_logger

logger = get_logger(__name__)


def _create_embeddings(api_key: str, embedding_model: str) -> OpenAIEmbeddings:
    if not api_key:
        raise ValueError("OPENAI_API_KEY가 설정되지 않았습니다.")
    return OpenAIEmbeddings(api_key=api_key, model=embedding_model)


def build_chroma_where(filters: dict[str, Any] | None) -> dict[str, Any] | None:
    """Convert a simple filter dictionary into a Chroma `where` filter expression."""
    if not filters:
        return None
    active = {k: v for k, v in filters.items() if v not in (None, "", "all")}
    if not active:
        return None
    if len(active) == 1:
        key, val = next(iter(active.items()))
        return {key: val}
    return {"$and": [{key: val} for key, val in active.items()]}


def get_collection_count(persist_dir: Path, collection_name: str) -> int:
    """Return number of chunks currently stored in Chroma without calling OpenAI."""
    if not persist_dir.exists():
        return 0
    try:
        client = chromadb.PersistentClient(path=str(persist_dir))
        collection = client.get_collection(name=collection_name)
        return int(collection.count())
    except Exception as exc:
        logger.warning("Failed to inspect Chroma collection %r: %s", collection_name, exc)
        return 0


def build_vectorstore(
    documents: list[Document],
    persist_dir: Path,
    api_key: str,
    embedding_model: str,
    collection_name: str,
    reset: bool = True,
) -> Chroma:
    """Create or rebuild the Chroma vector store safely on Windows."""
    persist_dir.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(persist_dir))

    if reset:
        try:
            client.delete_collection(name=collection_name)
        except Exception as exc:
            logger.warning("Skipping delete_collection(%r) before rebuild: %s", collection_name, exc)

    embeddings = _create_embeddings(api_key=api_key, embedding_model=embedding_model)
    vectorstore = Chroma(
        client=client,
        collection_name=collection_name,
        embedding_function=embeddings,
    )
    if documents:
        ids = [f"doc-{idx}" for idx in range(len(documents))]
        vectorstore.add_documents(documents=documents, ids=ids)
    return vectorstore


def load_vectorstore(
    persist_dir: Path,
    api_key: str,
    embedding_model: str,
    collection_name: str,
) -> Chroma:
    """Load an existing persisted Chroma vector store."""
    client = chromadb.PersistentClient(path=str(persist_dir))
    embeddings = _create_embeddings(api_key=api_key, embedding_model=embedding_model)
    return Chroma(
        client=client,
        collection_name=collection_name,
        embedding_function=embeddings,
    )


def create_retriever(
    vectorstore: Chroma,
    k: int = 5,
    filters: dict[str, Any] | None = None,
) -> Callable[[str, dict[str, Any] | None], list[Document]]:
    """Return a callable retriever supporting runtime metadata filters."""

    def retrieve(query: str, runtime_filters: dict[str, Any] | None = None) -> list[Document]:
        merged = {**(filters or {}), **(runtime_filters or {})}
        where = build_chroma_where(merged)
        search_kwargs: dict[str, Any] = {"k": k}
        if where:
            search_kwargs["filter"] = where
        return vectorstore.similarity_search(query, **search_kwargs)

    return retrieve
