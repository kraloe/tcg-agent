from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

from src.config import load_settings
from src.games import get_game_profile
from src.graph.nodes import _format_documents_for_prompt, _invoke_structured
from src.graph.workflow import build_stage1_graph, build_stage2_graph, build_stage3_graph
from src.ingestion.chunker import load_and_chunk_all
from src.ingestion.mtg_chunker import load_and_chunk_mtg_all
from src.ingestion.onepiece_chunker import load_and_chunk_onepiece_all
from src.ingestion.pokemon_chunker import load_and_chunk_pokemon_all

if TYPE_CHECKING:
    from src.games.base import GameProfile
from src.observability.logging_config import configure_logging, get_logger
from src.observability.tracing import (
    LocalTraceStore,
    TokenUsageCallbackHandler,
    build_run_config,
    configure_langsmith,
    format_execution_path,
)
from src.retrieval.hybrid import create_hybrid_retriever
from src.retrieval.vectorstore import create_retriever, get_collection_count, load_vectorstore
from src.retrieval.web_search import WebSearchClient

logger = get_logger(__name__)

JUDGE_SYSTEM_PROMPT = """당신은 유희왕 TCG/OCG AI 어시스턴트 답변의 품질을 평가하는 엄격한 심사관(LLM-as-a-Judge)입니다.
[사용자 질문], [검색된 근거 문서], [모델 생성 답변]을 비교해 아래 3가지 지표를 0.0~1.0 사이로 채점하세요.
1. faithfulness (근거 충실도): 생성된 답변이 검색된 문서에 근거하며 환각(없는 효과/금제 창작)이 없는가?
2. relevancy (질문 적합성): 질문의 핵심 요구 사항에 정확히 답하고 있는가?
3. ruling_accuracy (재정/시너지 정확성): 체인, 코스트, 발동 조건 등 유희왕 룰과 시너지 설명이 정확한가?
"""


class EvalCase(BaseModel):
    """Single benchmark test case for comparing Stage 1, 2, and 3 graphs."""

    id: str
    category: str
    question: str
    expected_route: str = "vectorstore"
    expected_keywords: list[str] = Field(default_factory=list)
    expect_fallback: bool = False


class JudgeScore(BaseModel):
    """Structured LLM-as-a-Judge evaluation metrics for an answer."""

    faithfulness: float = Field(ge=0.0, le=1.0)
    relevancy: float = Field(ge=0.0, le=1.0)
    ruling_accuracy: float = Field(ge=0.0, le=1.0)
    critique: str = ""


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
    retrieval_keyword_hit_rate: float = 0.0
    matched_keywords: list[str] = Field(default_factory=list)
    retry_count: int
    rewrite_triggered: bool
    doc_count: int
    latency_ms: float
    execution_path: str
    passed: bool
    generation_preview: str
    generation_full: str = ""
    missing_keywords: list[str] = Field(default_factory=list)
    retrieved_titles: list[str] = Field(default_factory=list)
    judge_faithfulness: float | None = None
    judge_relevancy: float | None = None
    judge_overall: float | None = None
    judge_critique: str = ""
    total_tokens: int = 0
    estimated_cost_usd: float = 0.0


class StageSummary(BaseModel):
    """Aggregated quantitative metrics for a single stage."""

    stage: int
    total_cases: int
    pass_rate: float
    avg_keyword_hit_rate: float
    avg_retrieval_hit_rate: float = 0.0
    hallucination_guard_rate: float
    route_accuracy: float | None = None
    rewrite_rate: float
    avg_retries: float
    avg_latency_ms: float
    avg_judge_score: float | None = None
    avg_tokens: float = 0.0
    total_cost_usd: float = 0.0
    category_pass_rates: dict[str, float] = Field(default_factory=dict)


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


def _score_judge(
    judge_llm: Any,
    question: str,
    docs: list[Any],
    generation: str,
    game_profile: GameProfile | None = None,
) -> tuple[float | None, float | None, float | None, str]:
    judge_prompt = game_profile.judge_prompt if game_profile is not None else JUDGE_SYSTEM_PROMPT
    try:
        context = _format_documents_for_prompt(docs)
        prompt = (
            f"[사용자 질문]\n{question}\n\n"
            f"[검색된 근거 문서]\n{context}\n\n"
            f"[모델 생성 답변]\n{generation}"
        )
        score = _invoke_structured(
            judge_llm,
            JudgeScore,
            [
                SystemMessage(content=judge_prompt),
                HumanMessage(content=prompt),
            ],
        )
        overall = round((score.faithfulness + score.relevancy + score.ruling_accuracy) / 3.0, 3)
        return (
            round(score.faithfulness, 3),
            round(score.relevancy, 3),
            overall,
            score.critique.strip(),
        )
    except Exception as exc:
        logger.warning("LLM-as-a-Judge scoring failed for question=%r: %s", question, exc)
        return None, None, None, ""


def evaluate_stage(
    stage: int,
    cases: list[EvalCase],
    graph: Any,
    max_retries: int = 2,
    trace_store: LocalTraceStore | None = None,
    progress_callback: Callable[[int, int, EvalCase], None] | None = None,
    judge_llm: Any | None = None,
    model_name: str = "gpt-4o-mini",
    game_profile: GameProfile | None = None,
) -> list[EvalResult]:
    """Run all benchmark cases against one compiled LangGraph stage and score them."""
    results: list[EvalResult] = []
    total = len(cases)

    for idx, case in enumerate(cases, start=1):
        if progress_callback is not None:
            progress_callback(idx, total, case)

        token_handler = TokenUsageCallbackHandler()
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
            "chat_history": [],
        }
        run_config = build_run_config(
            stage=stage,
            tags=["benchmark", case.category],
            metadata={"case_id": case.id, "category": case.category},
            run_name=f"benchmark-stage{stage}-{case.id}",
            callbacks=[token_handler],
        )

        started = time.perf_counter()
        final_state = graph.invoke(initial_state, config=run_config)
        latency_ms = round((time.perf_counter() - started) * 1000.0, 1)
        usage_summary = token_handler.summary(model=model_name)

        steps = final_state.get("steps") or []
        docs = final_state.get("documents") or []
        generation = str(final_state.get("generation") or "")
        actual_fallback = bool(final_state.get("insufficient_evidence", False))
        retry_count = int(final_state.get("retry_count", 0))
        rewrite_triggered = any(step.get("node") == "rewrite" for step in steps)
        actual_route = final_state.get("route") if stage == 3 else None
        route_match = (actual_route == case.expected_route) if stage == 3 else None
        fallback_correct = actual_fallback == case.expect_fallback

        judge_faith: float | None = None
        judge_rel: float | None = None
        judge_overall: float | None = None
        judge_critique = ""

        if case.expect_fallback:
            matched_keywords: list[str] = []
            missing_keywords: list[str] = []
            keyword_hit_rate = 1.0 if actual_fallback else 0.0
            retrieval_hit_rate = 1.0 if actual_fallback else 0.0
            passed = actual_fallback
        else:
            answer_text = generation.lower()
            docs_text = "\n".join(str(getattr(d, "page_content", "")) for d in docs).lower()

            matched_keywords = [kw for kw in case.expected_keywords if kw.lower() in answer_text]
            missing_keywords = [kw for kw in case.expected_keywords if kw not in matched_keywords]
            matched_doc_keywords = [kw for kw in case.expected_keywords if kw.lower() in docs_text]

            if case.expected_keywords:
                keyword_hit_rate = round(len(matched_keywords) / len(case.expected_keywords), 3)
                retrieval_hit_rate = round(len(matched_doc_keywords) / len(case.expected_keywords), 3)
            else:
                keyword_hit_rate = 1.0
                retrieval_hit_rate = 1.0

            passed = (not actual_fallback) and (keyword_hit_rate >= 0.5)

            if judge_llm is not None and not actual_fallback:
                judge_faith, judge_rel, judge_overall, judge_critique = _score_judge(
                    judge_llm=judge_llm,
                    question=case.question,
                    docs=docs,
                    generation=generation,
                    game_profile=game_profile,
                )

        execution_path = format_execution_path(steps)
        preview = generation.replace("\n", " ").strip()[:160]
        retrieved_titles = [
            str(
                (getattr(d, "metadata", None) or {}).get("card_name")
                or (getattr(d, "metadata", None) or {}).get("title")
                or "문서"
            )
            for d in docs[:6]
        ]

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
            retrieval_keyword_hit_rate=retrieval_hit_rate,
            matched_keywords=matched_keywords,
            missing_keywords=missing_keywords,
            retrieved_titles=retrieved_titles,
            retry_count=retry_count,
            rewrite_triggered=rewrite_triggered,
            doc_count=len(docs),
            latency_ms=latency_ms,
            execution_path=execution_path,
            passed=passed,
            generation_preview=preview,
            generation_full=generation,
            judge_faithfulness=judge_faith,
            judge_relevancy=judge_rel,
            judge_overall=judge_overall,
            judge_critique=judge_critique,
            total_tokens=int(usage_summary["total_tokens"]),
            estimated_cost_usd=float(usage_summary["estimated_cost_usd"]),
        )
        results.append(result)

        if trace_store is not None:
            trace_store.append(
                {
                    "game": game_profile.game_id if game_profile is not None else "yugioh",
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
                    "total_tokens": result.total_tokens,
                    "estimated_cost_usd": result.estimated_cost_usd,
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
        avg_ret_kw = (
            round(sum(r.retrieval_keyword_hit_rate for r in in_domain) / len(in_domain), 3)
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

        judge_scores = [r.judge_overall for r in stage_results if r.judge_overall is not None]
        avg_judge = round(sum(judge_scores) / len(judge_scores), 3) if judge_scores else None
        avg_tokens = round(sum(r.total_tokens for r in stage_results) / total, 1)
        total_cost = round(sum(r.estimated_cost_usd for r in stage_results), 6)

        by_cat: dict[str, list[EvalResult]] = {}
        for r in stage_results:
            by_cat.setdefault(r.category, []).append(r)
        category_pass_rates = {
            cat: round(sum(1 for r in items if r.passed) / len(items), 3)
            for cat, items in by_cat.items()
        }

        summaries[stage] = StageSummary(
            stage=stage,
            total_cases=total,
            pass_rate=pass_rate,
            avg_keyword_hit_rate=avg_kw,
            avg_retrieval_hit_rate=avg_ret_kw,
            hallucination_guard_rate=guard_rate,
            route_accuracy=route_accuracy,
            rewrite_rate=rewrite_rate,
            avg_retries=avg_retries,
            avg_latency_ms=avg_latency_ms,
            avg_judge_score=avg_judge,
            avg_tokens=avg_tokens,
            total_cost_usd=total_cost,
            category_pass_rates=category_pass_rates,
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


def save_report_with_history(
    results: list[EvalResult],
    summaries: dict[int, StageSummary],
    latest_path: Path,
    history_dir: Path,
) -> tuple[Path, Path]:
    """Save both the latest benchmark report and a timestamped history snapshot."""
    save_report(results, summaries, latest_path)
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    history_dir.mkdir(parents=True, exist_ok=True)
    snapshot_path = history_dir / f"report_{ts}.json"
    suffix = 1
    while snapshot_path.exists():
        snapshot_path = history_dir / f"report_{ts}_{suffix}.json"
        suffix += 1
    snapshot_path.write_text(latest_path.read_text(encoding="utf-8"), encoding="utf-8")
    return latest_path, snapshot_path


def list_report_history(history_dir: Path) -> list[Path]:
    """Return timestamped benchmark report snapshots sorted newest-first."""
    if not history_dir.exists():
        return []
    files = [p for p in history_dir.glob("report_*.json") if p.is_file()]
    files.sort(key=lambda p: p.name, reverse=True)
    return files


def load_report(path: Path) -> dict[str, Any] | None:
    """Load previously saved benchmark report JSON if present."""
    if not path.exists():
        return None
    try:
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as exc:
        logger.warning("Failed to load benchmark report %s: %s", path, exc)
        return None


def format_markdown_table(summaries: dict[int, StageSummary]) -> str:
    """Format StageSummary mapping into a readable Markdown comparison table."""
    lines = [
        "| Stage | 문항 수 | 전체 통과율 | 답변 적중률 | 검색 적중률 | 환각 방지율(OOD) | 라우팅 정확도 | Rewrite 비율 | Judge 점수 | 평균 지연(ms) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for stage, summary in sorted(summaries.items()):
        route_str = f"{summary.route_accuracy * 100:.1f}%" if summary.route_accuracy is not None else "-"
        judge_str = f"{summary.avg_judge_score * 100:.1f}%" if summary.avg_judge_score is not None else "-"
        lines.append(
            f"| Stage {stage} | {summary.total_cases} | "
            f"{summary.pass_rate * 100:.1f}% | "
            f"{summary.avg_keyword_hit_rate * 100:.1f}% | "
            f"{summary.avg_retrieval_hit_rate * 100:.1f}% | "
            f"{summary.hallucination_guard_rate * 100:.1f}% | "
            f"{route_str} | "
            f"{summary.rewrite_rate * 100:.1f}% | "
            f"{judge_str} | "
            f"{summary.avg_latency_ms:.1f} |"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Stage 1/2/3 benchmark comparison for the TCG Agent.")
    parser.add_argument("--game", choices=["yugioh", "mtg", "pokemon", "onepiece"], default="yugioh", help="Target TCG profile.")
    parser.add_argument("--stages", nargs="+", type=int, default=[1, 2, 3], choices=[1, 2, 3])
    parser.add_argument("--quick", action="store_true", help="Run 1 case per category (4 cases total).")
    parser.add_argument("--judge", action="store_true", help="Enable LLM-as-a-Judge faithfulness & relevancy scoring.")
    parser.add_argument(
        "--no-hybrid",
        action="store_true",
        help="Disable BM25+Vector hybrid fusion and use pure Chroma vector similarity only.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output JSON report path (defaults to data/eval[/<game>]/latest_report.json).",
    )
    args = parser.parse_args()

    settings = load_settings()
    configure_logging(settings.log_level)
    if not settings.openai_api_key:
        raise SystemExit("OPENAI_API_KEY가 설정되지 않았습니다. .env 파일을 확인해 주세요.")

    profile = get_game_profile(args.game)
    raw_dir = profile.resolve_raw_dir(settings)
    eval_dir = profile.resolve_eval_dir(settings)
    collection_name = profile.resolve_collection_name(settings)

    configure_langsmith(
        enabled=settings.langsmith_tracing,
        api_key=settings.langsmith_api_key,
        project=settings.langsmith_project,
        endpoint=settings.langsmith_endpoint,
    )

    chunk_count = get_collection_count(settings.chroma_persist_dir, collection_name)
    if chunk_count > 0:
        vectorstore = load_vectorstore(
            persist_dir=settings.chroma_persist_dir,
            api_key=settings.openai_api_key,
            embedding_model=settings.embedding_model,
            collection_name=collection_name,
        )
        base_retriever = create_retriever(vectorstore, k=settings.retrieval_k)
    else:
        base_retriever = None

    use_hybrid = (not args.no_hybrid) and settings.hybrid_search_enabled
    if use_hybrid and (raw_dir / "kr_seed_cards_rulings.json").exists():
        if profile.game_id == "mtg":
            raw_docs, _ = load_and_chunk_mtg_all(raw_dir)
        elif profile.game_id == "pokemon":
            raw_docs, _ = load_and_chunk_pokemon_all(raw_dir)
        elif profile.game_id == "onepiece":
            raw_docs, _ = load_and_chunk_onepiece_all(raw_dir)
        else:
            raw_docs, _ = load_and_chunk_all(raw_dir)
        retriever_fn = create_hybrid_retriever(
            vector_retriever_fn=base_retriever,
            documents=raw_docs,
            k=settings.retrieval_k,
            vector_weight=settings.vector_weight,
            bm25_weight=settings.bm25_weight,
        )
    elif base_retriever is not None:
        retriever_fn = base_retriever
    else:
        retriever_fn = lambda _q, _f=None: []  # noqa: E731

    web_client = WebSearchClient(
        tavily_api_key=settings.tavily_api_key,
        max_results=settings.web_search_max_results,
    )
    llm = ChatOpenAI(api_key=settings.openai_api_key, model=settings.chat_model, temperature=0)
    judge_llm = llm if args.judge else None

    cases = load_benchmark_cases(
        eval_dir / "benchmark_questions.json",
        per_category_limit=1 if args.quick else None,
    )
    trace_store = LocalTraceStore(settings.trace_log_path)

    all_results: list[EvalResult] = []
    for stage in sorted(set(args.stages)):
        if stage == 1:
            graph = build_stage1_graph(retriever_fn=retriever_fn, llm=llm, game_profile=profile)
        elif stage == 2:
            graph = build_stage2_graph(retriever_fn=retriever_fn, llm=llm, game_profile=profile)
        else:
            graph = build_stage3_graph(
                retriever_fn=retriever_fn,
                web_search_fn=web_client.search,
                llm=llm,
                game_profile=profile,
            )
        stage_results = evaluate_stage(
            stage=stage,
            cases=cases,
            graph=graph,
            max_retries=settings.max_retries,
            trace_store=trace_store,
            judge_llm=judge_llm,
            model_name=settings.chat_model,
            game_profile=profile,
        )
        all_results.extend(stage_results)

    summaries = summarize_results(all_results)
    out_path = args.output or (eval_dir / "latest_report.json")
    save_report(all_results, summaries, out_path)
    print(format_markdown_table(summaries))
    print(f"\nSaved report to {out_path}")


if __name__ == "__main__":
    main()
