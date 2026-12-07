from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st
from langchain_openai import ChatOpenAI

from src.config import Settings, resolve_fast_model
from src.evaluation.benchmark import (
    EvalResult,
    evaluate_stage,
    list_report_history,
    load_benchmark_cases,
    load_report,
    save_report_with_history,
    summarize_results,
)
from src.games import GameProfile, get_game_profile
from src.graph.workflow import build_stage1_graph, build_stage2_graph, build_stage3_graph
from src.retrieval.web_search import WebSearchClient
from src.ui.runtime import (
    build_runtime_retriever,
    get_app_settings,
    get_runtime_trace_store,
    load_cached_benchmark_cases,
)

settings: Settings = st.session_state.get("app_settings") or get_app_settings()
cfg: dict[str, Any] = st.session_state.get("runtime_cfg") or {}
game_id: str = cfg.get("game_id", "yugioh")
game_profile: GameProfile = cfg.get("game_profile") or get_game_profile(game_id)
game_eval_dir: Path = cfg.get("game_eval_dir") or game_profile.resolve_eval_dir(settings)

api_key: str = cfg.get("api_key", settings.openai_api_key)
chat_model: str = cfg.get("chat_model", settings.chat_model)
top_k: int = cfg.get("top_k", settings.retrieval_k)
max_retries: int = cfg.get("max_retries", settings.max_retries)
use_hybrid: bool = cfg.get("use_hybrid", True)
use_model_tiering: bool = cfg.get("use_model_tiering", True)
tavily_api_key: str = cfg.get("tavily_api_key", settings.tavily_api_key)
web_max_results: int = cfg.get("web_max_results", settings.web_search_max_results)

benchmark_path = game_eval_dir / "benchmark_questions.json"
report_path = game_eval_dir / "latest_report.json"
history_dir = game_eval_dir / "history"
sample_report_path = game_eval_dir / "sample_report.json"
trace_store = get_runtime_trace_store(settings, st.session_state)
session_report_key = f"session_bench_report_{game_id}"

st.title(f"{game_profile.short_label} · Stage 1 · 2 · 3 정량 벤치마크 비교", icon=":material/analytics:")
st.caption(
    f"`{game_profile.short_label}` 격리 평가셋 기준 답변 전용 키워드 적중률, OOD 환각 차단율, 라우팅 정확도, "
    "LLM-as-a-Judge 점수와 히스토리 Before/After 델타를 비교합니다."
)

raw_cases = load_cached_benchmark_cases(str(benchmark_path))
with st.expander(f"평가셋 미리보기 ({len(raw_cases)}문항)", icon=":material/menu_book:", expanded=False):
    if raw_cases:
        st.dataframe(
            pd.DataFrame(raw_cases),
            width="stretch",
            hide_index=True,
            alt="은어 재작성, 공식 재정, 실시간 메타, 도메인 외 질문으로 구성된 12문항 벤치마크 평가셋",
        )

with st.container(border=True):
    ctrl_col1, ctrl_col2, ctrl_col3 = st.columns([2, 2, 1], vertical_alignment="bottom")
    bench_stages = ctrl_col1.pills(
        "비교할 Stage 선택",
        options=[1, 2, 3],
        default=[1, 2, 3],
        selection_mode="multi",
        format_func=lambda s: f"Stage {s}",
        key="bench_stages_select",
    )
    bench_scope = ctrl_col2.segmented_control(
        "평가 범위",
        options=["빠른 비교 (4건)", "전체 평가셋 (12건)"],
        default="빠른 비교 (4건)",
        key="bench_scope_select",
    )
    enable_judge = ctrl_col3.toggle(
        "LLM-as-a-Judge",
        value=False,
        help="각 답변에 대해 충실도·질문 적합성·재정 정확성을 추가 채점합니다.",
        key="bench_enable_judge",
    )

    run_clicked = st.button("벤치마크 실행", icon=":material/play_arrow:", type="primary", width="content")

if run_clicked:
    if not api_key:
        st.error("벤치마크 실행을 위해 사이드바에 OpenAI API Key를 입력해 주세요.", title="API Key 누락")
    elif not bench_stages:
        st.warning("최소 1개 이상의 Stage를 선택해 주세요.")
    else:
        per_cat_limit = 1 if (bench_scope or "").startswith("빠른") else None
        run_cases = load_benchmark_cases(benchmark_path, per_category_limit=per_cat_limit)
        retriever_fn, current_chunks = build_runtime_retriever(
            settings=settings,
            api_key=api_key,
            k=top_k,
            use_hybrid=use_hybrid,
            game_id=game_id,
        )
        if current_chunks == 0 and not use_hybrid:
            st.warning("벡터 DB가 비어 있어 벡터 검색 결과는 0건으로 실행됩니다.")

        llm = ChatOpenAI(api_key=api_key, model=chat_model, temperature=0)
        fast_model = resolve_fast_model(chat_model)
        fast_llm = (
            ChatOpenAI(api_key=api_key, model=fast_model, temperature=0)
            if use_model_tiering and fast_model != chat_model
            else None
        )
        judge_llm = llm if enable_judge else None
        web_client = WebSearchClient(tavily_api_key=tavily_api_key, max_results=web_max_results)

        total_steps = len(bench_stages) * len(run_cases)
        progress_bar = st.progress(0, text="벤치마크 준비 중...")
        completed = 0
        collected_results: list[EvalResult] = []

        for stage in sorted(bench_stages):
            if stage == 1:
                graph = build_stage1_graph(retriever_fn=retriever_fn, llm=llm, game_profile=game_profile)
            elif stage == 2:
                graph = build_stage2_graph(
                    retriever_fn=retriever_fn,
                    llm=llm,
                    grader_llm=fast_llm,
                    rewriter_llm=fast_llm,
                    game_profile=game_profile,
                )
            else:
                graph = build_stage3_graph(
                    retriever_fn=retriever_fn,
                    web_search_fn=web_client.search,
                    llm=llm,
                    router_llm=fast_llm,
                    grader_llm=fast_llm,
                    rewriter_llm=fast_llm,
                    game_profile=game_profile,
                )

            def _on_progress(idx: int, total: int, case, cur_stage: int = stage) -> None:
                progress_bar.progress(
                    min(completed / max(total_steps, 1), 1.0),
                    text=f"Stage {cur_stage} 평가 중 ({idx}/{total}): {case.id}",
                )

            stage_res = evaluate_stage(
                stage=stage,
                cases=run_cases,
                graph=graph,
                max_retries=max(max_retries, 2),
                trace_store=trace_store,
                progress_callback=_on_progress,
                judge_llm=judge_llm,
                model_name=chat_model,
                game_profile=game_profile,
            )
            collected_results.extend(stage_res)
            completed += len(run_cases)
            progress_bar.progress(min(completed / max(total_steps, 1), 1.0))

        summaries = summarize_results(collected_results)
        progress_bar.empty()
        if settings.byok_only:
            st.session_state[session_report_key] = {
                "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "summaries": {str(st_num): summary.model_dump() for st_num, summary in summaries.items()},
                "results": [res.model_dump() for res in collected_results],
            }
            st.success("벤치마크 완료! 결과를 현재 브라우저 세션에 저장했습니다.")
        else:
            _, snap_path = save_report_with_history(collected_results, summaries, report_path, history_dir)
            st.success(f"벤치마크 완료! 최신 리포트 및 스냅샷(`{snap_path.name}`)을 저장했습니다.")
        st.rerun()

report_options: dict[str, Path | None] = {}
session_report = st.session_state.get(session_report_key)
if session_report is not None:
    report_options["내 세션 실행 리포트 (현재 브라우저)"] = None
if report_path.exists():
    report_options["최신 실행 리포트 (latest_report.json)"] = report_path
for snap in list_report_history(history_dir)[:12]:
    report_options[f"히스토리 스냅샷: {snap.stem}"] = snap
if sample_report_path.exists():
    report_options["기본 샘플 리포트 (sample_report.json)"] = sample_report_path

if report_options:
    sel_col1, sel_col2 = st.columns(2, vertical_alignment="bottom")
    option_labels = list(report_options.keys())
    primary_label = sel_col1.selectbox(
        "기준 리포트 (현재)",
        options=option_labels,
        index=0,
        key=f"bench_primary_report_{game_id}",
    )
    baseline_choices = ["비교 안 함", *option_labels]
    default_base_idx = 2 if len(baseline_choices) > 2 else 0
    baseline_label = sel_col2.selectbox(
        "비교 대상 리포트 (Baseline Delta)",
        options=baseline_choices,
        index=default_base_idx,
        key=f"bench_baseline_report_{game_id}",
    )

    def _resolve_report_choice(label: str) -> dict[str, Any] | None:
        target = report_options.get(label)
        if target is None:
            return session_report
        return load_report(target)

    saved_report = _resolve_report_choice(primary_label)
    baseline_report = (
        _resolve_report_choice(baseline_label)
        if baseline_label != "비교 안 함" and baseline_label != primary_label
        else None
    )
else:
    saved_report = None
    baseline_report = None
    primary_label = ""

if saved_report:
    is_sample = primary_label.startswith("기본 샘플")
    if is_sample:
        st.info(
            "아직 직접 실행한 리포트가 없어 내장된 **샘플 벤치마크 리포트(12문항 × 3 Stage)**를 미리보기로 표시하고 있습니다.",
            title="샘플 리포트 미리보기",
            icon=":material/preview:",
        )

    st.caption(f"리포트 생성 시각(UTC): `{saved_report.get('generated_at', '')}`")
    summaries_dict = saved_report.get("summaries", {})
    sorted_keys = sorted(summaries_dict.keys(), key=int)

    summary_rows: list[dict[str, Any]] = []
    chart_rows: list[dict[str, Any]] = []
    category_rows: list[dict[str, Any]] = []

    for stage_key in sorted_keys:
        s = summaries_dict[stage_key]
        stage_label = f"Stage {s['stage']}"
        pass_pct = round(s["pass_rate"] * 100, 1)
        ans_pct = round(s["avg_keyword_hit_rate"] * 100, 1)
        ret_pct = round(s.get("avg_retrieval_hit_rate", s["avg_keyword_hit_rate"]) * 100, 1)
        guard_pct = round(s["hallucination_guard_rate"] * 100, 1)
        judge_val = s.get("avg_judge_score")

        summary_rows.append(
            {
                "Stage": stage_label,
                "문항 수": s["total_cases"],
                "전체 통과율(%)": pass_pct,
                "답변 적중률(%)": ans_pct,
                "검색 적중률(%)": ret_pct,
                "환각 방지율(%)": guard_pct,
                "라우팅 정확도(%)": (
                    round(s["route_accuracy"] * 100, 1)
                    if s.get("route_accuracy") is not None
                    else None
                ),
                "Rewrite 비율(%)": round(s["rewrite_rate"] * 100, 1),
                "Judge 점수(%)": round(judge_val * 100, 1) if judge_val is not None else None,
                "평균 토큰": s.get("avg_tokens", 0.0),
                "총 비용(USD)": s.get("total_cost_usd", 0.0),
                "평균 지연(ms)": s["avg_latency_ms"],
            }
        )
        chart_rows.append(
            {
                "Stage": stage_label,
                "전체 통과율": pass_pct,
                "답변 적중률": ans_pct,
                "검색 적중률": ret_pct,
                "환각 방지율": guard_pct,
            }
        )
        cat_rates = s.get("category_pass_rates") or {}
        if cat_rates:
            category_rows.append(
                {
                    "Stage": stage_label,
                    **{cat: round(rate * 100, 1) for cat, rate in cat_rates.items()},
                }
            )

    best_pass = max((r["전체 통과율(%)"] for r in summary_rows), default=0.0)
    best_guard = max((r["환각 방지율(%)"] for r in summary_rows), default=0.0)
    stage3_route = next(
        (r["라우팅 정확도(%)"] for r in summary_rows if r["Stage"] == "Stage 3" and r["라우팅 정확도(%)"] is not None),
        None,
    )
    total_cost = sum(float(r["총 비용(USD)"]) for r in summary_rows)

    pass_delta = None
    guard_delta = None
    route_delta = None
    cost_delta = None
    if baseline_report and baseline_report.get("summaries"):
        b_sums = baseline_report["summaries"].values()
        b_pass = max((round(x["pass_rate"] * 100, 1) for x in b_sums), default=0.0)
        b_guard = max((round(x["hallucination_guard_rate"] * 100, 1) for x in b_sums), default=0.0)
        b_cost = sum(float(x.get("total_cost_usd", 0.0)) for x in b_sums)
        b_s3 = baseline_report["summaries"].get("3")
        b_route = (
            round(b_s3["route_accuracy"] * 100, 1)
            if b_s3 and b_s3.get("route_accuracy") is not None
            else None
        )
        pass_delta = f"{best_pass - b_pass:+.1f}%p vs 기준"
        guard_delta = f"{best_guard - b_guard:+.1f}%p vs 기준"
        if stage3_route is not None and b_route is not None:
            route_delta = f"{stage3_route - b_route:+.1f}%p vs 기준"
        cost_delta = f"{total_cost - b_cost:+.5f} USD"

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("최고 전체 통과율", f"{best_pass:.1f}%", delta=pass_delta)
    k2.metric("최고 OOD 환각 차단율", f"{best_guard:.1f}%", delta=guard_delta)
    k3.metric(
        "Stage 3 라우팅 정확도",
        f"{stage3_route:.1f}%" if stage3_route is not None else "-",
        delta=route_delta,
    )
    k4.metric("리포트 총 API 비용", f"${total_cost:.5f}", delta=cost_delta, delta_color="inverse")

    st.dataframe(
        pd.DataFrame(summary_rows),
        width="stretch",
        hide_index=True,
        alt="Stage별 통과율, 답변/검색 적중률, 환각 방지율, 라우팅 정확도, 비용 요약 테이블",
    )

    chart_col1, chart_col2 = st.columns(2)
    with chart_col1:
        chart_df = pd.DataFrame(chart_rows)
        st.echarts_chart(
            {
                "legend": {"top": 0},
                "tooltip": {"trigger": "axis", "valueFormatter": "%.1f%%"},
                "dataset": {"source": chart_df},
                "xAxis": {"type": "category"},
                "yAxis": {"type": "value", "max": 100, "name": "%"},
                "series": [
                    {"type": "bar", "name": col, "encode": {"x": "Stage", "y": col}}
                    for col in ["전체 통과율", "답변 적중률", "검색 적중률", "환각 방지율"]
                ],
            },
            height=340,
            key="benchmark_stage_bar",
            alt="Stage 1, 2, 3의 통과율·답변 적중률·검색 적중률·환각 방지율 비교 막대 차트",
        )

    with chart_col2:
        if category_rows:
            cat_df = pd.DataFrame(category_rows)
            cat_cols = [c for c in cat_df.columns if c != "Stage"]
            st.echarts_chart(
                {
                    "legend": {"top": 0},
                    "tooltip": {"trigger": "axis", "valueFormatter": "%.1f%%"},
                    "dataset": {"source": cat_df},
                    "xAxis": {"type": "category"},
                    "yAxis": {"type": "value", "max": 100, "name": "%"},
                    "series": [
                        {"type": "bar", "name": col, "encode": {"x": "Stage", "y": col}}
                        for col in cat_cols
                    ],
                },
                height=340,
                key="benchmark_category_bar",
                alt="카테고리별(은어 재작성, 공식 재정, 실시간 메타, 도메인 외) Stage 통과율 비교",
            )
        else:
            st.info("카테고리별 통과율 데이터가 포함된 최신 리포트를 생성하려면 벤치마크를 다시 실행하세요.")

    with st.expander("문항별 상세 평가 및 실패 케이스 분석", expanded=True):
        raw_results = saved_report.get("results", [])
        detail_df = pd.DataFrame(raw_results)
        if not detail_df.empty:
            only_failed = st.toggle("실패 문항만 보기", value=False, key="bench_only_failed")
            if only_failed and "passed" in detail_df.columns:
                detail_df = detail_df[detail_df["passed"] == False].reset_index(drop=True)  # noqa: E712
            else:
                detail_df = detail_df.reset_index(drop=True)

            cols = [
                "stage",
                "case_id",
                "category",
                "passed",
                "actual_route",
                "keyword_hit_rate",
                "retrieval_keyword_hit_rate",
                "judge_overall",
                "actual_fallback",
                "retry_count",
                "total_tokens",
                "latency_ms",
                "execution_path",
            ]
            available_cols = [c for c in cols if c in detail_df.columns]
            st.caption("행을 클릭하면 아래에 해당 문항의 누락 키워드·검색 문서·전체 생성 답변 인스펙터가 열립니다.")
            sel_event = st.dataframe(
                detail_df[available_cols],
                width="stretch",
                hide_index=True,
                on_select="rerun",
                selection_mode="single-row",
                key="bench_detail_table",
                column_config={
                    "passed": st.column_config.CheckboxColumn("통과"),
                    "keyword_hit_rate": st.column_config.ProgressColumn(
                        "답변 적중률", min_value=0.0, max_value=1.0, format="%.2f"
                    ),
                    "retrieval_keyword_hit_rate": st.column_config.ProgressColumn(
                        "검색 적중률", min_value=0.0, max_value=1.0, format="%.2f"
                    ),
                },
                alt="벤치마크 문항별 상세 통과 여부, 답변·검색 적중률, 실행 경로 테이블",
            )

            selected_rows = getattr(getattr(sel_event, "selection", None), "rows", []) or []
            if selected_rows:
                row_idx = selected_rows[0]
                if 0 <= row_idx < len(detail_df):
                    row_data = detail_df.iloc[row_idx].to_dict()
                    with st.container(border=True):
                        st.markdown(
                            f"**문항 상세 인스펙터 — `Stage {row_data.get('stage')}` / `{row_data.get('case_id')}` "
                            f"({'통과' if row_data.get('passed') else '실패'})**"
                        )
                        st.markdown(f"- **질문:** {row_data.get('question', '')}")
                        st.markdown(f"- **실행 경로:** `{row_data.get('execution_path', '')}`")
                        matched_kw = row_data.get("matched_keywords") or []
                        missing_kw = row_data.get("missing_keywords") or []
                        titles = row_data.get("retrieved_titles") or []
                        st.markdown(
                            f"- **적중 키워드:** `{', '.join(matched_kw) or '없음'}` · "
                            f"**누락 키워드:** `{', '.join(missing_kw) or '없음'}`"
                        )
                        if titles:
                            st.markdown(f"- **검색된 근거 문서:** {', '.join(titles)}")
                        if row_data.get("judge_critique"):
                            st.markdown(f"- **LLM-as-a-Judge 비평:** {row_data['judge_critique']}")
                        full_text = row_data.get("generation_full") or row_data.get("generation_preview") or ""
                        if full_text:
                            st.markdown("**생성 답변 원문**")
                            st.text(full_text)
else:
    st.info(
        "아직 저장된 벤치마크 리포트가 없습니다. 위에서 **벤치마크 실행** 버튼을 눌러 Stage 1·2·3 성능을 비교해 보세요.",
        title="저장된 리포트 없음",
        icon=":material/info:",
    )
