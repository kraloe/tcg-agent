from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

from langchain_core.documents import Document

from src.config import resolve_fast_model
from src.evaluation.benchmark import (
    EvalResult,
    StageSummary,
    list_report_history,
    load_report,
    save_report_with_history,
)
from src.graph.glossary import merge_glossary, preview_glossary_expansion
from src.graph.nodes import GradeDecision, RouteDecision
from src.graph.workflow import build_stage3_graph
from src.ingestion.ygoprodeck import YGOPRODeckClient
from src.observability.tracing import LocalTraceStore, TokenUsageCallbackHandler
from src.retrieval.hybrid import BM25Index, create_hybrid_retriever
from src.ui.demo_data import DEMO_SCENARIOS, hydrate_demo_scenario
from src.ui.runtime import build_dynamic_followups, format_chat_as_markdown


def test_resolve_fast_model_and_glossary_helpers() -> None:
    assert resolve_fast_model("gpt-4o") == "gpt-4o-mini"
    assert resolve_fast_model("gpt-4.1") == "gpt-4.1-mini"
    assert resolve_fast_model("gpt-4o-mini") == "gpt-4o-mini"

    merged = merge_glossary({"칙명": "왕궁의 칙명"})
    assert "칙명" in merged
    assert len(merged) > 22

    hits = preview_glossary_expansion("하루 우라라 패트랩 케어", {"칙명": "왕궁의 칙명"})
    terms = {t for t, _ in hits}
    assert "패트랩" in terms
    assert "케어" in terms
    assert "하루 우라라" in terms


def test_hybrid_retriever_reuses_prebuilt_bm25_index() -> None:
    docs = [
        Document(page_content="무덤의 지명자 제외 무효", metadata={"source_type": "card", "card_name": "무덤의 지명자"}),
        Document(page_content="하루 우라라 패에서 버리고 무효", metadata={"source_type": "card", "card_name": "하루 우라라"}),
    ]
    prebuilt = BM25Index(docs)
    retriever = create_hybrid_retriever(vector_retriever_fn=None, documents=[], k=2, bm25_index=prebuilt)
    res = retriever("무덤의 지명자", None)
    assert len(res) == 1
    assert res[0].metadata["card_name"] == "무덤의 지명자"


def test_ygoprodeck_merge_and_live_lookup(tmp_path: Path) -> None:
    out_path = tmp_path / "ygo.json"
    client = YGOPRODeckClient()
    _, added1, total1 = client.merge_and_save_cards(
        [{"name_en": "Ash Blossom & Joyous Spring", "ban_ocg": "Unlimited", "image_url": ""}],
        out_path,
    )
    assert (added1, total1) == (1, 1)

    _, added2, total2 = client.merge_and_save_cards(
        [
            {"name_en": "Ash Blossom & Joyous Spring", "ban_ocg": "Unlimited", "image_url": "https://img/ash.jpg"},
            {"name_en": "Mulcharmy Fuwalos", "ban_ocg": "Unlimited", "image_url": "https://img/fuwa.jpg"},
        ],
        out_path,
    )
    assert (added2, total2) == (1, 2)
    saved = json.loads(out_path.read_text(encoding="utf-8"))
    assert saved["cards"][0]["image_url"] == "https://img/ash.jpg"

    mock_resp = MagicMock()
    mock_resp.raise_for_status.return_value = None
    mock_resp.json.return_value = {
        "data": [
            {
                "id": 14558127,
                "name": "Ash Blossom & Joyous Spring",
                "type": "Tuner Monster",
                "race": "Zombie",
                "attribute": "FIRE",
                "level": 3,
                "desc": "Negate search/send/special summon from Deck.",
                "banlist_info": {"ban_ocg": "Unlimited", "ban_tcg": "Unlimited"},
                "card_images": [{"image_url": "https://images.ygoprodeck.com/images/cards/14558127.jpg"}],
            }
        ]
    }
    mock_session = MagicMock()
    mock_session.get.return_value = mock_resp
    live_client = YGOPRODeckClient(session=mock_session)
    live_docs = live_client.lookup_cards_live("하루 우라라 효과 알려줘", limit=2)
    assert len(live_docs) == 1
    assert live_docs[0].metadata["source_type"] == "api_live"
    assert live_docs[0].metadata["card_name_en"] == "Ash Blossom & Joyous Spring"


def test_stage3_live_card_lookup_enriches_sparse_local_results() -> None:
    @dataclass
    class _FakeResp:
        content: str

    class _MockLLM:
        def __init__(self) -> None:
            self._queue: list[Any] = [
                RouteDecision(route="vectorstore", reason="카드 효과 질의", search_query=""),
                GradeDecision(is_sufficient="yes", relevant_indices=[1], reason="충분", missing_aspects=""),
            ]

        def with_structured_output(self, _schema: type) -> _MockLLM:
            return self

        def invoke(self, _messages: list) -> Any:
            if self._queue:
                return self._queue.pop(0)
            return _FakeResp(content="### 1. 한줄 시너지 요약\n- 실시간 API 조회 결과입니다 [1].")

    live_doc = Document(
        page_content="Mulcharmy Fuwalos effect",
        metadata={"source_type": "api_live", "card_name": "Mulcharmy Fuwalos", "card_name_en": "Mulcharmy Fuwalos"},
    )
    graph = build_stage3_graph(
        retriever_fn=lambda _q, _f=None: [],
        web_search_fn=lambda _q: [],
        llm=_MockLLM(),
        card_lookup_fn=lambda _q: [live_doc],
    )
    final_state = graph.invoke(
        {
            "question": "Mulcharmy Fuwalos 효과 알려줘",
            "original_question": "Mulcharmy Fuwalos 효과 알려줘",
            "documents": [],
            "retry_count": 0,
            "max_retries": 2,
            "generation": "",
            "filters": {},
            "steps": [],
            "grade_result": "",
            "grade_reason": "",
            "missing_aspects": "",
            "query_history": [],
            "insufficient_evidence": False,
            "route": "vectorstore",
            "route_reason": "",
            "chat_history": [],
        }
    )
    assert final_state["insufficient_evidence"] is False
    assert any(s.get("live_api_count") == 1 for s in final_state["steps"] if s["node"] == "retrieve")


def test_trace_feedback_mixed_cost_and_benchmark_history(tmp_path: Path) -> None:
    # 1. Mixed-model callback cost tracking
    handler = TokenUsageCallbackHandler()
    msg1 = MagicMock()
    msg1.response_metadata = {"model_name": "gpt-4o-mini"}
    msg1.usage_metadata = {"input_tokens": 1000, "output_tokens": 500, "total_tokens": 1500}
    res1 = MagicMock()
    res1.llm_output = None
    res1.generations = [[MagicMock(message=msg1)]]
    handler.on_llm_end(res1)

    msg2 = MagicMock()
    msg2.response_metadata = {"model_name": "gpt-4o"}
    msg2.usage_metadata = {"input_tokens": 1000, "output_tokens": 500, "total_tokens": 1500}
    res2 = MagicMock()
    res2.llm_output = None
    res2.generations = [[MagicMock(message=msg2)]]
    handler.on_llm_end(res2)

    summary = handler.summary(model="gpt-4o")
    assert summary["total_tokens"] == 3000
    assert summary["estimated_cost_usd"] < 0.01  # mini + 4o combined

    # 2. Trace feedback persistence
    store = LocalTraceStore(tmp_path / "runs.jsonl")
    entry = store.append({"stage": 3, "question": "테스트 질문"})
    assert entry["trace_id"]
    assert store.update_feedback(entry["trace_id"], 1) is True
    loaded = store.load_recent(limit=5)
    assert loaded[0]["feedback"] == 1

    # 3. Benchmark history snapshots & sample report validation
    sample_path = Path(__file__).resolve().parent.parent / "data" / "eval" / "sample_report.json"
    sample = load_report(sample_path)
    assert sample is not None
    assert len(sample["results"]) == 36

    r = EvalResult(
        case_id="c1",
        category="slang_rewrite",
        stage=3,
        question="q",
        expected_route="vectorstore",
        expect_fallback=False,
        actual_fallback=False,
        fallback_correct=True,
        keyword_hit_rate=1.0,
        retry_count=0,
        rewrite_triggered=False,
        doc_count=1,
        latency_ms=10.0,
        execution_path="route → retrieve → generate",
        passed=True,
        generation_preview="ok",
    )
    s = StageSummary(
        stage=3,
        total_cases=1,
        pass_rate=1.0,
        avg_keyword_hit_rate=1.0,
        hallucination_guard_rate=1.0,
        rewrite_rate=0.0,
        avg_retries=0.0,
        avg_latency_ms=10.0,
    )
    latest_p, snap_p = save_report_with_history([r], {3: s}, tmp_path / "latest.json", tmp_path / "history")
    assert latest_p.exists() and snap_p.exists()
    assert len(list_report_history(tmp_path / "history")) == 1


def test_ui_demo_hydration_followups_and_markdown_export() -> None:
    catalog = [
        {"name_kr": "무덤의 지명자", "name_en": "Called by the Grave", "image_url": "https://img/called.jpg"},
        {"name_kr": "죽은 자의 소생", "name_en": "Monster Reborn", "image_url": "https://img/reborn.jpg"},
    ]
    first_key = next(iter(DEMO_SCENARIOS))
    hydrated = hydrate_demo_scenario(first_key, catalog)
    assert hydrated["docs"][0]["image_url"] == "https://img/called.jpg"

    followups = build_dynamic_followups(hydrated["docs"], route="vectorstore", actual_fallback=False)
    assert any("무덤의 지명자" in k for k in followups)
    assert build_dynamic_followups([], route="out_of_domain", actual_fallback=True) == {}

    md = format_chat_as_markdown(
        [
            {"role": "user", "content": "패트랩 케어 알려줘"},
            {"role": "assistant", "content": "무덤의 지명자 추천", "path_summary": "경로: `route → generate`", "docs": hydrated["docs"]},
        ]
    )
    assert "사용자 질문" in md and "무덤의 지명자" in md
