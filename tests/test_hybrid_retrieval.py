from __future__ import annotations

from langchain_core.documents import Document

from src.retrieval.hybrid import (
    BM25Index,
    create_hybrid_retriever,
    matches_metadata_filters,
    reciprocal_rank_fusion,
    tokenize_ko_en,
)


def test_tokenize_ko_en_generates_hangul_bigrams() -> None:
    tokens = tokenize_ko_en("무덤의 지명자 Ash Blossom")
    assert "지명자" in tokens
    assert "지명" in tokens
    assert "명자" in tokens
    assert "ash" in tokens
    assert "blossom" in tokens


def test_bm25_index_search_and_metadata_filter() -> None:
    docs = [
        Document(
            page_content="상대 묘지의 몬스터 1장을 대상으로 하고 발동한다. 효과를 무효로 한다.",
            metadata={"source_type": "card", "card_name": "무덤의 지명자"},
        ),
        Document(
            page_content="체인은 역순으로 해결되며 제외 시 불발이 발생할 수 있다.",
            metadata={"source_type": "ruling", "title": "공식 체인 재정"},
        ),
    ]
    index = BM25Index(docs)

    all_hits = index.search("무덤의 지명자", k=2)
    assert len(all_hits) == 1
    assert all_hits[0][0].metadata["card_name"] == "무덤의 지명자"

    ruling_only = index.search("무덤의 지명자", k=2, filters={"source_type": "ruling"})
    assert ruling_only == []
    assert matches_metadata_filters(docs[1].metadata, {"source_type": "ruling"}) is True


def test_reciprocal_rank_fusion_and_bm25_fallback() -> None:
    d1 = Document(page_content="무덤의 지명자 효과 설명", metadata={"source_type": "card", "card_name": "무덤의 지명자", "chunk_type": "summary"})
    d2 = Document(page_content="하루 우라라 효과 설명", metadata={"source_type": "card", "card_name": "하루 우라라", "chunk_type": "summary"})
    d3 = Document(page_content="증식의 G 효과 설명", metadata={"source_type": "card", "card_name": "증식의 G", "chunk_type": "summary"})

    fused = reciprocal_rank_fusion([[d1, d2], [d2, d3]], weights=[0.6, 0.4], k=3)
    assert len(fused) == 3
    assert "rrf_score" in fused[0].metadata
    # d2 appears in both lists so its RRF score beats d3
    names = [d.metadata["card_name"] for d in fused]
    assert names.index("하루 우라라") < names.index("증식의 G")

    hybrid = create_hybrid_retriever(
        vector_retriever_fn=lambda _q, _f=None: [],
        documents=[d1, d2, d3],
        k=2,
    )
    fallback_hits = hybrid("하루 우라라", None)
    assert len(fallback_hits) == 1
    assert fallback_hits[0].metadata["card_name"] == "하루 우라라"
