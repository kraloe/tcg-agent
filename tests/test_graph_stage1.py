from __future__ import annotations

from dataclasses import dataclass

from langchain_core.documents import Document

from src.graph.workflow import build_stage1_graph, get_mermaid_diagram


@dataclass
class _FakeResponse:
    content: str


class _FakeLLM:
    def __init__(self) -> None:
        self.calls: list[list] = []

    def invoke(self, messages: list) -> _FakeResponse:
        self.calls.append(messages)
        return _FakeResponse(
            content=(
                "### 1. 한줄 시너지 요약\n"
                "- 무덤의 지명자로 패에서 발동하는 몬스터 효과를 차단할 수 있습니다.\n\n"
                "### 2. 추천 카드 & 시너지 분석\n"
                "- 무덤의 지명자\n\n"
                "### 3. 재정 및 룰 판정 근거\n"
                "- 체인 역순 처리 기준 인용"
            )
        )


def test_stage1_graph_execution_and_stream() -> None:
    sample_docs = [
        Document(
            page_content="상대 묘지의 몬스터 1장을 대상으로 하고 발동할 수 있다.",
            metadata={"source_type": "card", "card_name": "무덤의 지명자", "chunk_type": "summary", "ban_ocg": "Semi-Limited"},
        ),
        Document(
            page_content="체인은 역순으로 해결됩니다.",
            metadata={"source_type": "ruling", "title": "공식 룰북 제4장", "chunk_type": "ruling", "ban_ocg": ""},
        ),
    ]

    def fake_retriever(query: str, filters: dict | None = None) -> list[Document]:
        assert "무덤의 지명자" in query
        return sample_docs

    fake_llm = _FakeLLM()
    graph = build_stage1_graph(retriever_fn=fake_retriever, llm=fake_llm)

    initial_state = {
        "question": "무덤의 지명자 체인 판정 알려줘",
        "original_question": "무덤의 지명자 체인 판정 알려줘",
        "documents": [],
        "retry_count": 0,
        "generation": "",
        "filters": {},
        "steps": [],
    }

    updates = list(graph.stream(initial_state, stream_mode="updates"))
    node_names = [next(iter(item.keys())) for item in updates]
    assert node_names == ["retrieve", "generate"]

    final_state = graph.invoke(initial_state)
    assert len(final_state["documents"]) == 2
    assert "한줄 시너지 요약" in final_state["generation"]
    assert [step["node"] for step in final_state["steps"]] == ["retrieve", "generate"]
    assert len(fake_llm.calls) == 2


def test_get_mermaid_diagram() -> None:
    diagram = get_mermaid_diagram()
    assert "retrieve" in diagram
    assert "generate" in diagram
