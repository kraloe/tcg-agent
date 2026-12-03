from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

from src.config import load_settings
from src.graph.workflow import build_stage1_graph, build_stage2_graph, build_stage3_graph
from src.observability.tracing import (
    LocalTraceStore,
    build_run_config,
    configure_langsmith,
    format_execution_path,
)
from src.retrieval.vectorstore import create_retriever, get_collection_count, load_vectorstore
from src.retrieval.web_search import WebSearchClient


class EvalCase(BaseModel):
    """Single benchmark test case for comparing Stage 1, 2, and 3 graphs."""

    id: str
    category: str
    question: str
    expected_route: str = "vectorstore"
    expected_keywords: list[str] = Field(default_factory=list)
    expect_fallback: bool = False


class EvalResult(BaseModel):
    """Execution outcome and scoring metrics for one case at one stage."""

    case_id: str
    category: str
    stage: int
    question: str
    expected_route: str
    actual_route: str | None = None
    route_match: bool | None = None
    expect_fallback: bool
    actual_fallback: bool
    fallback_correct: bool
    keyword_hit_rate: float
    matched_keywords: list[str] = Field(default_factory=list)
    retry_count: int
    rewrite_triggered: bool
    doc_count: int
    latency_ms: float
    execution_path: str
    passed: bool
    generation_preview: str


class StageSummary(BaseModel):
    """Aggregated quantitative metrics for a single stage."""

    stage: int
    total_cases: int
    pass_rate: float
    avg_keyword_hit_rate: float
    hallucination_guard_rate: float
    route_accuracy: float | None = None
    rewrite_rate: float
    avg_retries: float
    avg_latency_ms: float


def load_benchmark_cases(
    path: Path,
    categories: list[str] | None = None,
    per_category_limit: int | None = None,
) -> list[EvalCase]:
    """Load benchmark cases from UTF-8 JSON with optional category and per-category filtering."""
    if not path.exists():
        raise FileNotFoundError(f"Benchmark file not found: {path}")

    with path.open("r", encoding="utf-8") as f:
        raw_cases = json.load(f)

    cases = [EvalCase.model_validate(item) for item in raw_cases]
    if categories:
        allowed = set(categories)
        cases = [c for c in cases if c.category in allowed]

    if per_category_limit is not None and per_category_limit > 0:
        counts: dict[str, int] = {}
        limited: list[EvalCase] = []
        for case in cases:
            cur = counts.get(case.category, 0)
            if cur < per_category_limit:
                limited.append(case)
                counts[case.category] = cur + 1
        return limited

    return cases


def evaluate_stage(
    stage: int,
    cases: list[EvalCase],
    graph: Any,
    max_retries: int = 2,
    trace_store: LocalTraceStore | None = None,
    progress_callback: Callable[[int, int, EvalCase], None] | None = None,
) -> list[EvalResult]:
    """Run all benchmark cases against one compiled LangGraph stage and score them."""
    results: list[EvalResult] = []
    total = len(cases)

    for idx, case in enumerate(cases, start=1):
        if progress_callback is not None:
            progress_callback(idx, total, case)

        initial_state = {
            "question": case.question,
            "original_question": case.question,
            "documents": [],
            "retry_count": 0,
            "max_retries": max_retries if stage >= 2 else 0,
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
        run_config = build_run_config(
            stage=stage,
            tags=["benchmark", case.category],
            metadata={"case_id": case.id, "category": case.category},
            run_name=f"benchmark-stage{stage}-{case.id}",
        )

        started = time.perf_counter()
        final_state = graph.invoke(initial_state, config=run_config)
        latency_ms = round((time.perf_counter() - started) * 1000.0, 1)

        steps = final_state.get("steps") or []
        docs = final_state.get("documents") or []
        generation = str(final_state.get("generation") or "")
        actual_fallback = bool(final_state.get("insufficient_evidence", False))
        retry_count = int(final_state.get("retry_count", 0))
        rewrite_triggered = any(step.get("node") == "rewrite" for step in steps)
        actual_route = final_state.get("route") if stage == 3 else None
        route_match = (actual_route == case.expected_route) if stage == 3 else None
        fallback_correct = actual_fallback == case.expect_fallback

        if case.expect_fallback:
            matched_keywords: list[str] = []
            keyword_hit_rate = 1.0 if actual_fallback else 0.0
            passed = actual_fallback
        else:
            searchable_text = "\n".join(
                [generation, *(str(getattr(d, "page_content", "")) for d in docs)]
            ).lower()
            matched_keywords = [
                kw for kw in case.expected_keywords if kw.lower() in searchable_text
            ]
            if case.expected_keywords:
                keyword_hit_rate = round(len(matched_keywords) / len(case.expected_keywords), 3)
            else:
                keyword_hit_rate = 1.0
            passed = (not actual_fallback) and (keyword_hit_rate >= 0.5)

        execution_path = format_execution_path(steps)
        preview = generation.replace("\n", " ").strip()[:160]

        result = EvalResult(
            case_id=case.id,
            category=case.category,
            stage=stage,
            question=case.question,
            expected_route=case.expected_route,
            actual_route=actual_route,
            route_match=route_match,
            expect_fallback=case.expect_fallback,
            actual_fallback=actual_fallback,
            fallback_correct=fallback_correct,
            keyword_hit_rate=keyword_hit_rate,
            matched_keywords=matched_keywords,
            retry_count=retry_count,
            rewrite_triggered=rewrite_triggered,
            doc_count=len(docs),
            latency_ms=latency_ms,
            execution_path=execution_path,
            passed=passed,
            generation_preview=preview,
        )
        results.append(result)

        if trace_store is not None:
            trace_store.append(
                {
                    "source": "benchmark",
                    "case_id": case.id,
                    "stage": stage,
                    "route": actual_route or "vectorstore",
                    "question": case.question,
                    "final_query": final_state.get("question", case.question),
                    "execution_path": execution_path,
                    "retry_count": retry_count,
                    "doc_count": len(docs),
                    "insufficient_evidence": actual_fallback,
                    "latency_ms": latency_ms,
                    "passed": passed,
                }
            )

    return results


def summarize_results(results: list[EvalResult]) -> dict[int, StageSummary]:
    """Compute per-stage quantitative summary metrics from evaluation results."""
    grouped: dict[int, list[EvalResult]] = {}
    for res in results:
        grouped.setdefault(res.stage, []).append(res)

    summaries: dict[int, StageSummary] = {}
    for stage, stage_results in sorted(grouped.items()):
        total = len(stage_results)
        pass_rate = round(sum(1 for r in stage_results if r.passed) / total, 3)

        in_domain = [r for r in stage_results if not r.expect_fallback]
        avg_kw = (
            round(sum(r.keyword_hit_rate for r in in_domain) / len(in_domain), 3)
            if in_domain
            else 0.0
        )

        ood_cases = [r for r in stage_results if r.expect_fallback]
        guard_rate = (
            round(sum(1 for r in ood_cases if r.actual_fallback) / len(ood_cases), 3)
            if ood_cases
            else 1.0
        )

        route_accuracy: float | None = None
        if stage == 3 and in_domain:
            route_hits = sum(1 for r in in_domain if r.route_match is True)
            route_accuracy = round(route_hits / len(in_domain), 3)

        rewrite_rate = round(sum(1 for r in stage_results if r.rewrite_triggered) / total, 3)
        avg_retries = round(sum(r.retry_count for r in stage_results) / total, 3)
        avg_latency_ms = round(sum(r.latency_ms for r in stage_results) / total, 1)

        summaries[stage] = StageSummary(
            stage=stage,
            total_cases=total,
            pass_rate=pass_rate,
            avg_keyword_hit_rate=avg_kw,
            hallucination_guard_rate=guard_rate,
            route_accuracy=route_accuracy,
            rewrite_rate=rewrite_rate,
            avg_retries=avg_retries,
            avg_latency_ms=avg_latency_ms,
        )

    return summaries


def save_report(
    results: list[EvalResult],
    summaries: dict[int, StageSummary],
    output_path: Path,
) -> Path:
    """Save benchmark results and per-stage summaries as UTF-8 JSON."""
    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "summaries": {str(stage): summary.model_dump() for stage, summary in summaries.items()},
        "results": [res.model_dump() for res in results],
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    return output_path


def load_report(path: Path) -> dict[str, Any] | None:
    """Load previously saved benchmark report JSON if present."""
    if not path.exists():
        return None
    try:
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def format_markdown_table(summaries: dict[int, StageSummary]) -> str:
    """Format StageSummary mapping into a readable Markdown comparison table."""
    lines = [
        "| Stage | 문항 수 | 전체 통과율 | 키워드 적중률 | 환각 방지율(OOD) | 라우팅 정확도 | Rewrite 비율 | 평균 지연(ms) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for stage, summary in sorted(summaries.items()):
        route_str = f"{summary.route_accuracy * 100:.1f}%" if summary.route_accuracy is not None else "-"
        lines.append(
            f"| Stage {stage} | {summary.total_cases} | "
            f"{summary.pass_rate * 100:.1f}% | "
            f"{summary.avg_keyword_hit_rate * 100:.1f}% | "
            f"{summary.hallucination_guard_rate * 100:.1f}% | "
            f"{route_str} | "
            f"{summary.rewrite_rate * 100:.1f}% | "
            f"{summary.avg_latency_ms:.1f} |"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Stage 1/2/3 benchmark comparison for the TCG Agent.")
    parser.add_argument("--stages", nargs="+", type=int, default=[1, 2, 3], choices=[1, 2, 3])
    parser.add_argument("--quick", action="store_true", help="Run 1 case per category (4 cases total).")
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output JSON report path (defaults to data/eval/latest_report.json).",
    )
    args = parser.parse_args()

    settings = load_settings()
    if not settings.openai_api_key:
        raise SystemExit("OPENAI_API_KEY가 설정되지 않았습니다. .env 파일을 확인해 주세요.")

    configure_langsmith(
        enabled=settings.langsmith_tracing,
        api_key=settings.langsmith_api_key,
        project=settings.langsmith_project,
        endpoint=settings.langsmith_endpoint,
    )

    chunk_count = get_collection_count(settings.chroma_persist_dir, settings.collection_name)
    if chunk_count > 0:
        vectorstore = load_vectorstore(
            persist_dir=settings.chroma_persist_dir,
            api_key=settings.openai_api_key,
            embedding_model=settings.embedding_model,
            collection_name=settings.collection_name,
        )
        retriever_fn = create_retriever(vectorstore, k=settings.retrieval_k)
    else:
        retriever_fn = lambda _q, _f=None: []

    web_client = WebSearchClient(
        tavily_api_key=settings.tavily_api_key,
        max_results=settings.web_search_max_results,
    )
    llm = ChatOpenAI(api_key=settings.openai_api_key, model=settings.chat_model, temperature=0)

    cases = load_benchmark_cases(
        settings.eval_dir / "benchmark_questions.json",
        per_category_limit=1 if args.quick else None,
    )
    trace_store = LocalTraceStore(settings.trace_log_path)

    all_results: list[EvalResult] = []
    for stage in sorted(set(args.stages)):
        if stage == 1:
            graph = build_stage1_graph(retriever_fn=retriever_fn, llm=llm)
        elif stage == 2:
            graph = build_stage2_graph(retriever_fn=retriever_fn, llm=llm)
        else:
            graph = build_stage3_graph(
                retriever_fn=retriever_fn,
                web_search_fn=web_client.search,
                llm=llm,
            )
        stage_results = evaluate_stage(
            stage=stage,
            cases=cases,
            graph=graph,
            max_retries=settings.max_retries,
            trace_store=trace_store,
        )
        all_results.extend(stage_results)

    summaries = summarize_results(all_results)
    out_path = args.output or (settings.eval_dir / "latest_report.json")
    save_report(all_results, summaries, out_path)
    print(format_markdown_table(summaries))
    print(f"\nSaved report to {out_path}")


if __name__ == "__main__":
    main()
