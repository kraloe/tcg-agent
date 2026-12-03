from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from langchain_core.documents import Document

from src.graph.nodes import GradeDecision, RewriteOutput
from src.graph.workflow import build_stage2_graph, get_mermaid_diagram


@dataclass
class _FakeResponse:
    content: str


class _StructuredQueueLLM:
    """Fake LLM supporting `.with_structured_output(schema)` and plain `.invoke(...)`."""

    def __init__(
        self,
        structured_results: list[Any] | None = None,
        text_response: str = "### 1. 한줄 시너지 요약\n- 테스트 답변",
    ) -> None:
        self._structured_results = list(structured_results or [])
        self._text_response = text_response
        self.structured_calls: list[type] = []
        self.generate_calls: list[list] = []

    def with_structured_output(self, schema: type) -> _StructuredQueueLLM:
        self._active_schema = schema
        return self

    def invoke(self, messages: list) -> Any:
        if hasattr(self, "_active_schema"):
            schema = self._active_schema
            delattr(self, "_active_schema")
            self.structured_calls.append(schema)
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
    }


def test_stage2_direct_pass_without_rewrite() -> None:
    docs = [
        Document(
            page_content="상대 묘지의 몬스터 1장을 대상으로 하고 발동할 수 있다.",
            metadata={"source_type": "card", "card_name": "무덤의 지명자", "chunk_type": "summary"},
        ),
        Document(
            page_content="체인은 역순으로 해결됩니다.",
            metadata={"source_type": "ruling", "title": "공식 룰북 제4장", "chunk_type": "ruling"},
        ),
        Document(
            page_content="전혀 무관한 카드",
            metadata={"source_type": "card", "card_name": "기타", "chunk_type": "summary"},
        ),
    ]

    llm = _StructuredQueueLLM(
        structured_results=[
            GradeDecision(
                is_sufficient="yes",
                relevant_indices=[1, 2],
                reason="무덤의 지명자 효과와 체인 역순 판정 근거가 충분합니다.",
                missing_aspects="",
            )
        ],
        text_response="### 1. 한줄 시너지 요약\n- 체인 3 무덤의 지명자로 하루 우라라를 무효화합니다.",
    )

    graph = build_stage2_graph(retriever_fn=lambda _q, _f=None: docs, llm=llm)
    final_state = graph.invoke(_base_state("하루 우라라에 체인해서 무덤의 지명자 발동 시 판정은?"))

    assert [s["node"] for s in final_state["steps"]] == [
        "retrieve",
        "grade_documents",
        "generate",
    ]
    assert final_state["retry_count"] == 0
    assert len(final_state["documents"]) == 2
    assert final_state["insufficient_evidence"] is False
    assert "무덤의 지명자" in final_state["generation"]


def test_stage2_rewrite_loop_then_pass() -> None:
    seen_queries: list[str] = []

    def dynamic_retriever(query: str, _filters: dict | None = None) -> list[Document]:
        seen_queries.append(query)
        if "묘지 특수 소환" in query:
            return [
                Document(
                    page_content="상대 묘지의 몬스터를 제외하고 효과를 무효화한다.",
                    metadata={"source_type": "card", "card_name": "무덤의 지명자", "chunk_type": "summary"},
                ),
                Document(
                    page_content="자신 또는 상대 묘지의 몬스터 1장을 특수 소환한다.",
                    metadata={"source_type": "card", "card_name": "죽은 자의 소생", "chunk_type": "summary"},
                ),
            ]
        return [
            Document(
                page_content="덱에서 몬스터 1장을 묘지로 보낸다.",
                metadata={"source_type": "card", "card_name": "어리석은 매장", "chunk_type": "summary"},
            )
        ]

    llm = _StructuredQueueLLM(
        structured_results=[
            GradeDecision(
                is_sufficient="no",
                relevant_indices=[],
                reason="은어('패트랩', '케어', '무덤 부활')로 인해 무효화 및 묘지 특수 소환 근거가 부족합니다.",
                missing_aspects="묘지 특수 소환 효과 및 패 발동 효과 무효화 카드",
            ),
            RewriteOutput(
                rewritten_query="묘지 특수 소환 및 패 발동 효과 무효화",
                replaced_terms=["패트랩 → 패 발동 효과", "케어 → 효과 무효화", "무덤 부활 → 묘지 특수 소환"],
                reason="은어를 공식 카드 텍스트 키워드로 변환",
            ),
            GradeDecision(
                is_sufficient="yes",
                relevant_indices=[1, 2],
                reason="무덤의 지명자와 죽은 자의 소생이 모두 검색되어 충분합니다.",
                missing_aspects="",
            ),
        ],
        text_response="### 1. 한줄 시너지 요약\n- 무덤의 지명자와 죽은 자의 소생 조합을 추천합니다.",
    )

    graph = build_stage2_graph(retriever_fn=dynamic_retriever, llm=llm)
    original_q = "패트랩 케어용 무덤 부활 카드 추천해줘"
    final_state = graph.invoke(_base_state(original_q, max_retries=2))

    assert [s["node"] for s in final_state["steps"]] == [
        "retrieve",
        "grade_documents",
        "rewrite",
        "retrieve",
        "grade_documents",
        "generate",
    ]
    assert seen_queries == [
        "패트랩 케어용 무덤 부활 카드 추천해줘",
        "묘지 특수 소환 및 패 발동 효과 무효화",
    ]
    assert final_state["retry_count"] == 1
    assert final_state["original_question"] == original_q
    assert final_state["question"] == "묘지 특수 소환 및 패 발동 효과 무효화"
    assert final_state["query_history"] == seen_queries
    assert final_state["insufficient_evidence"] is False


def test_stage2_max_retries_triggers_safe_fallback() -> None:
    llm = _StructuredQueueLLM(
        structured_results=[
            GradeDecision(
                is_sufficient="no",
                relevant_indices=[],
                reason="유희왕 카드 DB와 무관한 질문입니다 (1차).",
                missing_aspects="유희왕 공식 카드 텍스트 부재",
            ),
            RewriteOutput(
                rewritten_query="리자몽 관련 몬스터 카드 효과",
                replaced_terms=[],
                reason="1차 재작성",
            ),
            GradeDecision(
                is_sufficient="no",
                relevant_indices=[],
                reason="유희왕 카드 DB와 무관한 질문입니다 (2차).",
                missing_aspects="유희왕 공식 카드 텍스트 부재",
            ),
            RewriteOutput(
                rewritten_query="화염 속성 드래곤족 몬스터 특수 소환",
                replaced_terms=[],
                reason="2차 재작성",
            ),
            GradeDecision(
                is_sufficient="no",
                relevant_indices=[],
                reason="여전히 질문과 일치하는 공식 카드/재정 근거가 없습니다.",
                missing_aspects="포켓몬 카드 데이터 미보유",
            ),
        ]
    )

    graph = build_stage2_graph(
        retriever_fn=lambda _q, _f=None: [
            Document(page_content="무관한 문서", metadata={"source_type": "card", "card_name": "증원"})
        ],
        llm=llm,
    )
    final_state = graph.invoke(_base_state("포켓몬 카드 리자몽 ex 덱 시너지 알려줘", max_retries=2))

    assert [s["node"] for s in final_state["steps"]] == [
        "retrieve",
        "grade_documents",
        "rewrite",
        "retrieve",
        "grade_documents",
        "rewrite",
        "retrieve",
        "grade_documents",
        "fallback",
    ]
    assert final_state["retry_count"] == 2
    assert final_state["insufficient_evidence"] is True
    assert "근거 부족으로 인한 안전 종료" in final_state["generation"]
    assert len(llm.generate_calls) == 0


def test_stage2_mermaid_diagram_contains_cycle_nodes() -> None:
    diagram = get_mermaid_diagram(stage=2)
    for node in ["retrieve", "grade_documents", "rewrite", "generate", "fallback"]:
        assert node in diagram
