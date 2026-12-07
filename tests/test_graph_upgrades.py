from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from langchain_core.documents import Document

from src.graph.nodes import GradeDecision, RouteDecision
from src.graph.workflow import build_stage3_graph, get_mermaid_diagram


@dataclass
class _FakeResponse:
    content: str


class _UpgradeQueueLLM:
    def __init__(self, structured_results: list[Any], text_response: str = "### 1. 한줄 시너지 요약\n- 응답") -> None:
        self._structured_results = list(structured_results)
        self._text_response = text_response
        self.generate_calls: list[list] = []

    def with_structured_output(self, schema: type) -> _UpgradeQueueLLM:
        self._active_schema = schema
        return self

    def invoke(self, messages: list) -> Any:
        if hasattr(self, "_active_schema"):
            delattr(self, "_active_schema")
            return self._structured_results.pop(0)
        self.generate_calls.append(messages)
        return _FakeResponse(content=self._text_response)


def _state(question: str, chat_history: list[dict[str, str]] | None = None) -> dict[str, Any]:
    return {
        "question": question,
        "original_question": question,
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
        "chat_history": chat_history or [],
    }


def test_stage3_ood_fast_exit_skips_retrieval() -> None:
    retriever_calls: list[str] = []
    web_calls: list[str] = []

    llm = _UpgradeQueueLLM(
        structured_results=[
            RouteDecision(
                route="out_of_domain",
                reason="포켓몬 카드 질문으로 유희왕 도메인 외입니다.",
                search_query="",
            )
        ]
    )

    graph = build_stage3_graph(
        retriever_fn=lambda q, _f=None: retriever_calls.append(q) or [],
        web_search_fn=lambda q: web_calls.append(q) or [],
        llm=llm,
    )
    final_state = graph.invoke(_state("포켓몬 카드 리자몽 ex 덱 시너지 알려줘"))

    assert [s["node"] for s in final_state["steps"]] == ["route_query", "fallback"]
    assert final_state["insufficient_evidence"] is True
    assert final_state["retry_count"] == 0
    assert retriever_calls == []
    assert web_calls == []
    assert len(llm.generate_calls) == 0
    assert "근거 부족으로 인한 안전 종료" in final_state["generation"]
    assert "fallback" in get_mermaid_diagram(stage=3)


def test_stage3_multiturn_chat_history_injected_into_prompts() -> None:
    doc = Document(
        page_content="선언한 카드와 원래 카드명이 같은 카드 1장을 덱에서 제외한다.",
        metadata={"source_type": "card", "card_name": "말살의 지명자"},
    )
    llm = _UpgradeQueueLLM(
        structured_results=[
            RouteDecision(route="vectorstore", reason="대체 카드 시너지 질의", search_query=""),
            GradeDecision(is_sufficient="yes", relevant_indices=[1], reason="충분", missing_aspects=""),
        ],
        text_response="### 1. 한줄 시너지 요약\n- 말살의 지명자 [1]를 추천합니다.",
    )
    graph = build_stage3_graph(
        retriever_fn=lambda _q, _f=None: [doc],
        web_search_fn=lambda _q: [],
        llm=llm,
    )
    history = [
        {"role": "user", "content": "패트랩 케어 카드 추천해줘"},
        {"role": "assistant", "content": "무덤의 지명자를 추천합니다."},
    ]
    final_state = graph.invoke(_state("방금 추천한 카드 대체재는?", chat_history=history))

    assert final_state["insufficient_evidence"] is False
    assert len(llm.generate_calls) == 1
    human_prompt = llm.generate_calls[0][1].content
    assert "[이전 대화 맥락]" in human_prompt
    assert "무덤의 지명자" in human_prompt
