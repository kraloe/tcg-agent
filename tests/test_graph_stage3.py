from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from langchain_core.documents import Document

from src.graph.nodes import GradeDecision, RewriteOutput, RouteDecision
from src.graph.workflow import build_stage3_graph, get_mermaid_diagram


@dataclass
class _FakeResponse:
    content: str


class _Stage3QueueLLM:
    def __init__(
        self,
        structured_results: list[Any],
        text_response: str = "### 1. 한줄 시너지 요약\n- Stage 3 응답",
    ) -> None:
        self._structured_results = list(structured_results)
        self._text_response = text_response
        self.generate_calls: list[list] = []

    def with_structured_output(self, schema: type) -> _Stage3QueueLLM:
        self._active_schema = schema
        return self

    def invoke(self, messages: list) -> Any:
        if hasattr(self, "_active_schema"):
            delattr(self, "_active_schema")
            return self._structured_results.pop(0)
        self.generate_calls.append(messages)
        return _FakeResponse(content=self._text_response)


def _base_state(question: str, max_retries: int = 2) -> dict[str, Any]:
    return {
        "question": question,
        "original_question": question,
        "documents": [],
        "retry_count": 0,
        "max_retries": max_retries,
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
    }


def test_stage3_vectorstore_route_with_rewrite() -> None:
    vector_queries: list[str] = []
    web_queries: list[str] = []

    def fake_retriever(query: str, _filters: dict | None = None) -> list[Document]:
        vector_queries.append(query)
        if "묘지 특수 소환" in query:
            return [
                Document(
                    page_content="상대 묘지의 몬스터를 제외하고 효과를 무효화한다.",
                    metadata={"source_type": "card", "card_name": "무덤의 지명자"},
                )
            ]
        return [
            Document(
                page_content="덱에서 몬스터 1장을 묘지로 보낸다.",
                metadata={"source_type": "card", "card_name": "어리석은 매장"},
            )
        ]

    def fake_web(query: str) -> list[Document]:
        web_queries.append(query)
        return []

    llm = _Stage3QueueLLM(
        structured_results=[
            RouteDecision(route="vectorstore", reason="카드 효과 시너지 질문", search_query=""),
            GradeDecision(
                is_sufficient="no",
                relevant_indices=[],
                reason="은어 질의로 인해 무효화 카드 미검색",
                missing_aspects="묘지 특수 소환 및 패 발동 효과 무효화",
            ),
            RewriteOutput(
                rewritten_query="묘지 특수 소환 및 패 발동 효과 무효화",
                replaced_terms=["패트랩 → 패 발동 효과"],
                reason="공식 용어로 재작성",
            ),
            GradeDecision(
                is_sufficient="yes",
                relevant_indices=[1],
                reason="무덤의 지명자 검색 확인",
                missing_aspects="",
            ),
        ]
    )

    graph = build_stage3_graph(retriever_fn=fake_retriever, web_search_fn=fake_web, llm=llm)
    final_state = graph.invoke(_base_state("패트랩 케어용 무덤 부활 카드 추천해줘"))

    assert [s["node"] for s in final_state["steps"]] == [
        "route_query",
        "retrieve",
        "grade_documents",
        "rewrite",
        "retrieve",
        "grade_documents",
        "generate",
    ]
    assert web_queries == []
    assert len(vector_queries) == 2
    assert final_state["route"] == "vectorstore"
    assert final_state["retry_count"] == 1


def test_stage3_web_search_route() -> None:
    vector_calls: list[str] = []
    web_calls: list[str] = []

    def fake_retriever(query: str, _filters: dict | None = None) -> list[Document]:
        vector_calls.append(query)
        return []

    def fake_web(query: str) -> list[Document]:
        web_calls.append(query)
        return [
            Document(
                page_content="[웹 메타 검색] OCG 2026 Tier List",
                metadata={
                    "source_type": "web",
                    "title": "OCG 2026 Tier List",
                    "url": "https://example.com/tier",
                    "chunk_type": "web_meta",
                },
            )
        ]

    llm = _Stage3QueueLLM(
        structured_results=[
            RouteDecision(
                route="web_search",
                reason="최신 대회 티어 및 금제 동향 질문",
                search_query="유희왕 OCG 최신 대회 티어 덱 금제",
            ),
            GradeDecision(
                is_sufficient="yes",
                relevant_indices=[1],
                reason="최신 OCG 티어 웹 근거 충분",
                missing_aspects="",
            ),
        ],
        text_response="### 1. 한줄 시너지 요약\n- 최신 OCG 티어 동향 요약입니다.",
    )

    graph = build_stage3_graph(retriever_fn=fake_retriever, web_search_fn=fake_web, llm=llm)
    final_state = graph.invoke(_base_state("최근 유희왕 OCG 대회 티어 덱과 금제 동향 알려줘"))

    assert [s["node"] for s in final_state["steps"]] == [
        "route_query",
        "web_search",
        "grade_documents",
        "generate",
    ]
    assert vector_calls == []
    assert web_calls == ["유희왕 OCG 최신 대회 티어 덱 금제"]
    assert final_state["route"] == "web_search"


def test_stage3_hybrid_route_merges_sources() -> None:
    def fake_retriever(_query: str, _filters: dict | None = None) -> list[Document]:
        return [
            Document(
                page_content="체인은 역순으로 해결됩니다.",
                metadata={"source_type": "ruling", "title": "공식 룰북 제4장"},
            )
        ]

    def fake_web(_query: str) -> list[Document]:
        return [
            Document(
                page_content="최근 대회에서 무덤의 지명자 채용률이 높습니다.",
                metadata={"source_type": "web", "title": "OCG Staple Report", "url": "https://example.com/staples"},
            )
        ]

    llm = _Stage3QueueLLM(
        structured_results=[
            RouteDecision(
                route="hybrid",
                reason="최신 대회 채용 추세와 공식 체인 판정을 함께 요구함",
                search_query="유희왕 OCG 무덤의 지명자 증식의 G 채용 추세",
            ),
            GradeDecision(
                is_sufficient="yes",
                relevant_indices=[1, 2],
                reason="공식 재정과 웹 메타 근거 모두 확보",
                missing_aspects="",
            ),
        ]
    )

    graph = build_stage3_graph(retriever_fn=fake_retriever, web_search_fn=fake_web, llm=llm)
    final_state = graph.invoke(
        _base_state("최근 유희왕 OCG 메타에서 무덤의 지명자 채용 추세와 체인 판정 알려줘")
    )

    assert [s["node"] for s in final_state["steps"]] == [
        "route_query",
        "hybrid_retrieve",
        "grade_documents",
        "generate",
    ]
    source_types = {d.metadata["source_type"] for d in final_state["documents"]}
    assert source_types == {"ruling", "web"}


def test_stage3_web_route_max_retries_fallback() -> None:
    llm = _Stage3QueueLLM(
        structured_results=[
            RouteDecision(route="web_search", reason="외부 검색 시도", search_query="포켓몬 카드 리자몽 ex"),
            GradeDecision(
                is_sufficient="no",
                relevant_indices=[],
                reason="유희왕 도메인 외 질문",
                missing_aspects="유희왕 카드/재정 근거 부재",
            ),
            RewriteOutput(
                rewritten_query="유희왕 리자몽 관련 카드",
                replaced_terms=[],
                reason="도메인 확인 재시도",
            ),
            GradeDecision(
                is_sufficient="no",
                relevant_indices=[],
                reason="유희왕 관련 근거 없음",
                missing_aspects="유희왕 도메인 외 질문",
            ),
        ]
    )

    graph = build_stage3_graph(
        retriever_fn=lambda _q, _f=None: [],
        web_search_fn=lambda _q: [
            Document(page_content="포켓몬 카드 게임 문서", metadata={"source_type": "web", "title": "Pokemon TCG"})
        ],
        llm=llm,
    )
    final_state = graph.invoke(_base_state("포켓몬 카드 리자몽 ex 덱 시너지 알려줘", max_retries=1))

    assert [s["node"] for s in final_state["steps"]] == [
        "route_query",
        "web_search",
        "grade_documents",
        "rewrite",
        "web_search",
        "grade_documents",
        "fallback",
    ]
    assert final_state["insufficient_evidence"] is True
    assert final_state["retry_count"] == 1
    assert len(llm.generate_calls) == 0


def test_stage3_mermaid_diagram() -> None:
    diagram = get_mermaid_diagram(stage=3)
    for node in [
        "route_query",
        "retrieve",
        "web_search",
        "hybrid_retrieve",
        "grade_documents",
        "rewrite",
        "generate",
        "fallback",
    ]:
        assert node in diagram
