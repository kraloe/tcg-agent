from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any, Callable

from langchain_core.documents import Document

from src.observability.logging_config import get_logger

logger = get_logger(__name__)

_TOKEN_RE = re.compile(r"[가-힣a-z0-9]+")
_HANGUL_ONLY_RE = re.compile(r"^[가-힣]+$")


def tokenize_ko_en(text: str) -> list[str]:
    """Tokenize mixed Korean/English card text with 2-char Hangul bigrams for partial matches."""
    if not text:
        return []

    tokens: list[str] = []
    for raw in _TOKEN_RE.findall(text.lower()):
        tokens.append(raw)
        if _HANGUL_ONLY_RE.match(raw) and len(raw) >= 3:
            for idx in range(len(raw) - 1):
                tokens.append(raw[idx : idx + 2])
    return tokens


def matches_metadata_filters(
    metadata: dict[str, Any] | None,
    filters: dict[str, Any] | None,
) -> bool:
    """Return True when document metadata satisfies all non-empty runtime filters."""
    if not filters:
        return True
    meta = metadata or {}
    for key, expected in filters.items():
        if expected in (None, "", "all"):
            continue
        actual = meta.get(key)
        if isinstance(expected, str):
            if str(actual or "").strip().lower() != expected.strip().lower():
                return False
        elif actual != expected:
            return False
    return True


class BM25Index:
    """Zero-dependency Okapi BM25 lexical index tailored for Korean/English Yu-Gi-Oh! chunks."""

    def __init__(self, documents: list[Document], k1: float = 1.5, b: float = 0.75) -> None:
        self.documents = list(documents)
        self.k1 = k1
        self.b = b
        self._doc_freqs: list[Counter[str]] = []
        self._doc_lengths: list[int] = []
        self._idf: dict[str, float] = {}

        df_counter: Counter[str] = Counter()
        for doc in self.documents:
            meta = doc.metadata or {}
            searchable = " ".join(
                str(part)
                for part in (
                    meta.get("card_name", ""),
                    meta.get("card_name_en", ""),
                    meta.get("title", ""),
                    doc.page_content,
                )
                if part
            )
            tokens = tokenize_ko_en(searchable)
            tf = Counter(tokens)
            self._doc_freqs.append(tf)
            self._doc_lengths.append(len(tokens))
            df_counter.update(tf.keys())

        num_docs = len(self.documents)
        self._avgdl = (sum(self._doc_lengths) / num_docs) if num_docs else 0.0
        for term, df in df_counter.items():
            self._idf[term] = math.log(1.0 + (num_docs - df + 0.5) / (df + 0.5))

    def search(
        self,
        query: str,
        k: int = 5,
        filters: dict[str, Any] | None = None,
    ) -> list[tuple[Document, float]]:
        """Score documents with Okapi BM25 and return top-k positive matches."""
        if not self.documents or k <= 0:
            return []
        query_tokens = tokenize_ko_en(query)
        if not query_tokens:
            return []

        unique_terms = list(dict.fromkeys(query_tokens))
        avgdl = self._avgdl or 1.0
        scored: list[tuple[Document, float]] = []

        for idx, doc in enumerate(self.documents):
            if not matches_metadata_filters(doc.metadata, filters):
                continue
            tf_map = self._doc_freqs[idx]
            doc_len = self._doc_lengths[idx]
            score = 0.0
            for term in unique_terms:
                tf = tf_map.get(term, 0)
                if tf == 0:
                    continue
                idf = self._idf.get(term, 0.0)
                denom = tf + self.k1 * (1.0 - self.b + self.b * (doc_len / avgdl))
                score += idf * ((tf * (self.k1 + 1.0)) / denom)
            if score > 0.0:
                scored.append((doc, score))

        scored.sort(key=lambda item: item[1], reverse=True)
        return scored[:k]


def _doc_dedup_key(doc: Document) -> tuple[str, str, str, str]:
    meta = doc.metadata or {}
    return (
        str(meta.get("source_type", "")),
        str(meta.get("card_name", "") or meta.get("title", "")),
        str(meta.get("chunk_type", "")),
        doc.page_content[:120],
    )


def reciprocal_rank_fusion(
    ranked_lists: list[list[Document]],
    weights: list[float] | None = None,
    k: int = 5,
    rrf_k: int = 60,
) -> list[Document]:
    """Fuse multiple ranked Document lists via weighted Reciprocal Rank Fusion (RRF)."""
    if not ranked_lists or k <= 0:
        return []

    resolved_weights = weights if weights and len(weights) == len(ranked_lists) else [1.0] * len(ranked_lists)
    scores: dict[tuple[str, str, str, str], float] = {}
    exemplars: dict[tuple[str, str, str, str], Document] = {}

    for docs, weight in zip(ranked_lists, resolved_weights):
        if weight <= 0:
            continue
        for rank, doc in enumerate(docs, start=1):
            key = _doc_dedup_key(doc)
            scores[key] = scores.get(key, 0.0) + (weight / (rrf_k + rank))
            if key not in exemplars:
                exemplars[key] = doc

    ordered_keys = sorted(scores.keys(), key=lambda key: scores[key], reverse=True)[:k]
    fused: list[Document] = []
    for key in ordered_keys:
        doc = exemplars[key]
        meta = {**(doc.metadata or {}), "rrf_score": round(scores[key], 4)}
        fused.append(Document(page_content=doc.page_content, metadata=meta))
    return fused


def create_hybrid_retriever(
    vector_retriever_fn: Callable[[str, dict[str, Any] | None], list[Document]] | None,
    documents: list[Document],
    k: int = 5,
    vector_weight: float = 0.6,
    bm25_weight: float = 0.4,
    bm25_index: BM25Index | None = None,
) -> Callable[[str, dict[str, Any] | None], list[Document]]:
    """Build a hybrid Dense+BM25 retriever using Reciprocal Rank Fusion."""
    active_bm25 = bm25_index if bm25_index is not None else BM25Index(documents)

    def retrieve(query: str, runtime_filters: dict[str, Any] | None = None) -> list[Document]:
        vector_docs: list[Document] = []
        if vector_retriever_fn is not None:
            try:
                vector_docs = list(vector_retriever_fn(query, runtime_filters) or [])
            except TypeError:
                vector_docs = list(vector_retriever_fn(query) or [])
            except Exception as exc:
                logger.warning("Vector retrieval failed; falling back to BM25 only: %s", exc)

        bm25_docs = [doc for doc, _score in active_bm25.search(query, k=max(k, 5), filters=runtime_filters)]
        if not vector_docs:
            return reciprocal_rank_fusion([bm25_docs], weights=[1.0], k=k)
        if not bm25_docs:
            return reciprocal_rank_fusion([vector_docs], weights=[1.0], k=k)

        return reciprocal_rank_fusion(
            [vector_docs, bm25_docs],
            weights=[vector_weight, bm25_weight],
            k=k,
        )

    return retrieve
