from __future__ import annotations

from pathlib import Path
from typing import Any

from langchain_core.documents import Document

from src.evaluation.benchmark import (
    evaluate_stage,
    format_markdown_table,
    load_benchmark_cases,
    load_report,
    save_report,
    summarize_results,
)
from src.observability.tracing import LocalTraceStore

BENCHMARK_PATH = Path(__file__).resolve().parent.parent / "data" / "eval" / "benchmark_questions.json"


def test_benchmark_dataset_integrity() -> None:
    cases = load_benchmark_cases(BENCHMARK_PATH)
    assert len(cases) == 12

    categories = {c.category for c in cases}
    assert categories == {"slang_rewrite", "ruling_exact", "live_meta", "out_of_domain"}

    quick_cases = load_benchmark_cases(BENCHMARK_PATH, per_category_limit=1)
    assert len(quick_cases) == 4
    assert {c.category for c in quick_cases} == categories


class _MockStageGraph:
    """Deterministic fake compiled graph simulating Stage 1, 2, and 3 behavior."""

    def __init__(self, stage: int) -> None:
        self.stage = stage

    def invoke(self, initial_state: dict[str, Any], config: dict[str, Any] | None = None) -> dict[str, Any]:
        q = initial_state["question"]
        if self.stage == 1:
            # Stage 1 fails slang & OOD guard
            if "패트랩" in q:
                gen = "관련 카드 정보를 찾기 어렵습니다."
            elif "포켓몬" in q:
                gen = "포켓몬 카드 시너지를 임의로 생성했습니다."
            else:
                gen = "무덤의 지명자 제외 무효 및 체인 처리 안내"
            return {
                **initial_state,
                "generation": gen,
                "documents": [Document(page_content=gen)],
                "insufficient_evidence": False,
                "retry_count": 0,
                "steps": [{"node": "retrieve"}, {"node": "generate"}],
            }

        if self.stage == 2:
            if "포켓몬" in q:
                return {
                    **initial_state,
                    "generation": "근거 부족 안전 종료",
                    "documents": [],
                    "insufficient_evidence": True,
                    "retry_count": 2,
                    "steps": [{"node": "retrieve"}, {"node": "rewrite", "retry_count": 1}, {"node": "fallback"}],
                }
            if "패트랩" in q:
                gen = "무덤의 지명자와 죽은 자의 소생 추천"
                return {
                    **initial_state,
                    "question": "묘지 특수 소환 및 패 발동 효과 무효화",
                    "generation": gen,
                    "documents": [Document(page_content=gen)],
                    "insufficient_evidence": False,
                    "retry_count": 1,
                    "steps": [
                        {"node": "retrieve"},
                        {"node": "grade_documents", "grade_result": "no"},
                        {"node": "rewrite", "retry_count": 1},
                        {"node": "retrieve"},
                        {"node": "grade_documents", "grade_result": "yes"},
                        {"node": "generate"},
                    ],
                }
            gen = "무덤의 지명자 제외 무효 안내"
            return {
                **initial_state,
                "generation": gen,
                "documents": [Document(page_content=gen)],
                "insufficient_evidence": False,
                "retry_count": 0,
                "steps": [{"node": "retrieve"}, {"node": "grade_documents", "grade_result": "yes"}, {"node": "generate"}],
            }

        # Stage 3
        if "포켓몬" in q:
            return {
                **initial_state,
                "route": "web_search",
                "generation": "근거 부족 안전 종료",
                "documents": [],
                "insufficient_evidence": True,
                "retry_count": 1,
                "steps": [{"node": "route_query", "route": "web_search"}, {"node": "fallback"}],
            }
        if "티어 덱" in q:
            gen = "최근 OCG 티어 덱 및 금제 동향 요약"
            return {
                **initial_state,
                "route": "web_search",
                "generation": gen,
                "documents": [Document(page_content=gen, metadata={"source_type": "web"})],
                "insufficient_evidence": False,
                "retry_count": 0,
                "steps": [
                    {"node": "route_query", "route": "web_search"},
                    {"node": "web_search"},
                    {"node": "grade_documents", "grade_result": "yes"},
                    {"node": "generate"},
                ],
            }
        gen = "무덤의 지명자와 죽은 자의 소생 추천, 제외 및 무효 판정"
        return {
            **initial_state,
            "route": "vectorstore",
            "generation": gen,
            "documents": [Document(page_content=gen)],
            "insufficient_evidence": False,
            "retry_count": 1 if "패트랩" in q else 0,
            "steps": [
                {"node": "route_query", "route": "vectorstore"},
                {"node": "retrieve"},
                *(
                    [{"node": "rewrite", "retry_count": 1}, {"node": "retrieve"}]
                    if "패트랩" in q
                    else []
                ),
                {"node": "grade_documents", "grade_result": "yes"},
                {"node": "generate"},
            ],
        }


def test_evaluate_and_compare_stage1_vs_stage2_vs_stage3(tmp_path: Path) -> None:
    quick_cases = load_benchmark_cases(BENCHMARK_PATH, per_category_limit=1)
    trace_store = LocalTraceStore(tmp_path / "runs.jsonl")

    all_results = []
    for stage in (1, 2, 3):
        all_results.extend(
            evaluate_stage(
                stage=stage,
                cases=quick_cases,
                graph=_MockStageGraph(stage),
                trace_store=trace_store,
            )
        )

    summaries = summarize_results(all_results)
    assert summaries[1].hallucination_guard_rate == 0.0
    assert summaries[2].hallucination_guard_rate == 1.0
    assert summaries[3].hallucination_guard_rate == 1.0
    assert summaries[3].pass_rate > summaries[1].pass_rate
    assert summaries[3].route_accuracy == 1.0

    report_path = save_report(all_results, summaries, tmp_path / "report.json")
    loaded = load_report(report_path)
    assert loaded is not None
    assert len(loaded["results"]) == 12  # 4 cases * 3 stages
    assert len(trace_store.load_recent(limit=50)) == 12

    md = format_markdown_table(summaries)
    assert "Stage 1" in md and "Stage 2" in md and "Stage 3" in md


def test_benchmark_answer_only_scoring_and_llm_judge(tmp_path: Path) -> None:
    from dataclasses import dataclass

    from src.evaluation.benchmark import EvalCase, JudgeScore

    @dataclass
    class _JudgeLLM:
        def with_structured_output(self, _schema: type) -> _JudgeLLM:
            return self

        def invoke(self, _messages: list) -> JudgeScore:
            return JudgeScore(
                faithfulness=0.9,
                relevancy=0.8,
                ruling_accuracy=1.0,
                critique="근거에 충실함",
            )

    class _LeakageGraph:
        def invoke(self, initial_state: dict[str, Any], config: dict[str, Any] | None = None) -> dict[str, Any]:
            # Retrieved doc has keywords, but generation omitted them!
            return {
                **initial_state,
                "generation": "일반적인 설명만 출력했습니다.",
                "documents": [Document(page_content="무덤의 지명자 죽은 자의 소생")],
                "insufficient_evidence": False,
                "retry_count": 0,
                "steps": [{"node": "retrieve"}, {"node": "generate"}],
            }

    case = EvalCase(
        id="leak-01",
        category="slang_rewrite",
        question="패트랩 케어 카드",
        expected_route="vectorstore",
        expected_keywords=["무덤의 지명자", "죽은 자의 소생"],
        expect_fallback=False,
    )
    results = evaluate_stage(
        stage=2,
        cases=[case],
        graph=_LeakageGraph(),
        judge_llm=_JudgeLLM(),
    )
    assert len(results) == 1
    res = results[0]
    assert res.keyword_hit_rate == 0.0
    assert res.retrieval_keyword_hit_rate == 1.0
    assert res.passed is False
    assert res.judge_overall == 0.9
    assert res.judge_critique == "근거에 충실함"
