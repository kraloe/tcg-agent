from __future__ import annotations

import time

import pandas as pd
import streamlit as st
from langchain_openai import ChatOpenAI

from src.config import load_settings
from src.evaluation.benchmark import (
    EvalResult,
    evaluate_stage,
    load_benchmark_cases,
    load_report,
    save_report,
    summarize_results,
)
from src.graph.workflow import (
    build_stage1_graph,
    build_stage2_graph,
    build_stage3_graph,
    get_mermaid_diagram,
)
from src.ingestion.chunker import load_and_chunk_all
from src.ingestion.ygoprodeck import YGOPRODeckClient
from src.observability.tracing import (
    LocalTraceStore,
    build_run_config,
    configure_langsmith,
    format_execution_path,
)
from src.retrieval.vectorstore import (
    build_vectorstore,
    create_retriever,
    get_collection_count,
    load_vectorstore,
)
from src.retrieval.web_search import WebSearchClient

st.set_page_config(
    page_title="유희왕 TCG AI 덱 시너지 & 룰 어드바이저 (Stage 4: Full Pipeline)",
    page_icon="🃏",
    layout="wide",
)

settings = load_settings()
trace_store = LocalTraceStore(settings.trace_log_path)
benchmark_path = settings.eval_dir / "benchmark_questions.json"
report_path = settings.eval_dir / "latest_report.json"

st.title("🃏 유희왕 TCG AI 덱 시너지 & 룰 어드바이저 (Stage 4: Full Pipeline)")
st.caption(
    "LangGraph Multi-Tool Agentic RAG + LangSmith 경로 추적 + Stage 1·2·3 정량 벤치마크 대시보드"
)

if "messages" not in st.session_state:
    st.session_state.messages = []
if "pending_prompt" not in st.session_state:
    st.session_state.pending_prompt = None


def _render_docs_expander(docs: list[dict]) -> None:
    with st.expander(f"🔍 검색된 카드·재정·웹 근거 보기 ({len(docs)}건)", expanded=False):
        for idx, doc_info in enumerate(docs, start=1):
            header = (
                f"**[{idx}] {doc_info['title']}** "
                f"(`{doc_info['source_type']}` / `{doc_info['chunk_type']}`)"
            )
            if doc_info.get("ban_ocg"):
                header += f" | OCG: `{doc_info['ban_ocg']}`"
            if doc_info.get("url"):
                header += f" | [출처 링크]({doc_info['url']})"
            st.markdown(header)
            st.text(doc_info["content"])


def _build_runtime_retriever(api_key: str, k: int):
    current_chunks = get_collection_count(settings.chroma_persist_dir, settings.collection_name)
    if current_chunks > 0:
        vectorstore = load_vectorstore(
            persist_dir=settings.chroma_persist_dir,
            api_key=api_key,
            embedding_model=settings.embedding_model,
            collection_name=settings.collection_name,
        )
        return create_retriever(vectorstore, k=k), current_chunks
    return (lambda _q, _f=None: []), 0


with st.sidebar:
    st.header("⚙️ 설정 & 에이전트 모드")
    agent_mode = st.radio(
        "에이전트 모드",
        options=[
            "Stage 3: Multi-Tool Agentic RAG (Router + 웹 메타 검색)",
            "Stage 2: Agentic RAG (Grader + Rewrite 루프)",
            "Stage 1: 기본 선형 RAG (비교용)",
        ],
        index=0,
    )
    if agent_mode.startswith("Stage 3"):
        selected_stage = 3
    elif agent_mode.startswith("Stage 2"):
        selected_stage = 2
    else:
        selected_stage = 1

    if selected_stage >= 2:
        max_retries = st.slider(
            "최대 재검색 횟수 (max_retries)",
            min_value=1,
            max_value=3,
            value=settings.max_retries,
        )
    else:
        max_retries = 0

    api_key = st.text_input(
        "OpenAI API Key",
        value=settings.openai_api_key,
        type="password",
        placeholder="sk-...",
    )
    chat_model = st.selectbox(
        "Chat 모델",
        options=["gpt-4o-mini", "gpt-4o"],
        index=0 if settings.chat_model == "gpt-4o-mini" else 1,
    )
    top_k = st.slider("벡터 검색 Top-K", min_value=3, max_value=10, value=settings.retrieval_k)
    source_filter_label = st.radio(
        "벡터 검색 소스 필터",
        options=["전체", "카드 효과만", "공식 재정만"],
        index=0,
    )
    source_filter_map = {
        "전체": None,
        "카드 효과만": {"source_type": "card"},
        "공식 재정만": {"source_type": "ruling"},
    }
    runtime_filters = source_filter_map[source_filter_label] or {}

    st.divider()
    st.subheader("🌐 실시간 웹 검색 설정")
    tavily_api_key = st.text_input(
        "Tavily API Key (선택)",
        value=settings.tavily_api_key,
        type="password",
        placeholder="비워 두면 무료 DuckDuckGo 자동 사용",
    )
    web_max_results = st.slider(
        "웹 검색 결과 수",
        min_value=2,
        max_value=6,
        value=settings.web_search_max_results,
    )
    active_web_backend = "Tavily API" if tavily_api_key.strip() else "DuckDuckGo (ddgs 무료)"
    st.caption(f"활성 웹 검색 백엔드: **{active_web_backend}**")

    st.divider()
    st.subheader("📡 LangSmith 경로 추적 설정")
    langsmith_enabled = st.checkbox(
        "LangSmith 트레이싱 활성화",
        value=settings.langsmith_tracing,
    )
    langsmith_api_key = st.text_input(
        "LangSmith API Key",
        value=settings.langsmith_api_key,
        type="password",
        placeholder="lsv2_...",
    )
    langsmith_project = st.text_input(
        "LangSmith 프로젝트명",
        value=settings.langsmith_project,
    )
    ls_status = configure_langsmith(
        enabled=langsmith_enabled,
        api_key=langsmith_api_key,
        project=langsmith_project,
        endpoint=settings.langsmith_endpoint,
    )
    if ls_status["active"]:
        st.success(ls_status["reason"])
    else:
        st.caption(f"트레이싱 상태: {ls_status['reason']}")

    st.divider()
    st.subheader("📦 데이터 & 인덱스 관리")
    chunk_count = get_collection_count(settings.chroma_persist_dir, settings.collection_name)
    st.metric("색인된 Chroma 청크 수", f"{chunk_count}개")

    if st.button("1. YGOPRODeck 스테이플 카드 수집", use_container_width=True):
        with st.spinner("YGOPRODeck API에서 스테이플 카드 수집 중..."):
            try:
                client = YGOPRODeckClient()
                cards = client.fetch_cards(staple=True, limit=50)
                out_path = settings.raw_data_dir / "ygoprodeck_cards.json"
                client.save_cards(cards, out_path)
                st.success(f"스테이플 카드 {len(cards)}장을 저장했습니다: {out_path.name}")
            except Exception as exc:
                st.error(f"YGOPRODeck 수집 실패: {exc}")

    if st.button("2. 벡터 DB 인덱스 구축 / 갱신", use_container_width=True):
        if not api_key:
            st.error("벡터 임베딩을 위해 OpenAI API Key를 먼저 입력해 주세요.")
        else:
            with st.spinner("카드·재정 청킹 및 ChromaDB 색인 중..."):
                try:
                    docs, stats = load_and_chunk_all(settings.raw_data_dir)
                    build_vectorstore(
                        documents=docs,
                        persist_dir=settings.chroma_persist_dir,
                        api_key=api_key,
                        embedding_model=settings.embedding_model,
                        collection_name=settings.collection_name,
                        reset=True,
                    )
                    st.success(
                        f"색인 완료! 총 {stats['total_chunks']}청크 "
                        f"(시드 {stats['seed_cards']} + API {stats['api_cards_added']}장, 재정 {stats['total_rulings']}건)"
                    )
                    st.rerun()
                except Exception as exc:
                    st.error(f"인덱스 구축 실패: {exc}")

    st.divider()
    st.subheader("🗺️ Stage 로드맵")
    st.markdown(
        "- **Stage 1 (완료)**: `Retrieve → Generate`\n"
        "- **Stage 2 (완료)**: `Grader + Rewrite` 조건부 재검색 & 안전 종료\n"
        "- **Stage 3 (완료)**: `Router` + 실시간 대회 메타 웹 검색 병행\n"
        "- **Stage 4 (완료)**: LangSmith 경로 추적 & 정량 벤치마크 대시보드"
    )
    with st.expander(f"LangGraph 흐름도 (Stage {selected_stage} Mermaid)", expanded=False):
        st.code(get_mermaid_diagram(stage=selected_stage), language="mermaid")


if not api_key:
    st.warning("사이드바에 **OpenAI API Key**를 입력하거나 `.env` 파일에 설정해 주세요.")
if chunk_count == 0:
    st.info(
        "아직 벡터 DB가 구축되지 않았습니다. 카드·재정/하이브리드 질의를 사용하려면 사이드바에서 "
        "**'2. 벡터 DB 인덱스 구축 / 갱신'** 버튼을 눌러 먼저 색인해 주세요."
    )

tab_chat, tab_benchmark, tab_traces = st.tabs(
    ["💬 에이전트 채팅", "📊 Stage 1·2·3 벤치마크 비교", "🔍 실행 트레이스 로그"]
)

with tab_chat:
    st.markdown("#### 💡 테스트 시나리오 예시 질문")
    example_prompts = [
        "패트랩 케어용 무덤 부활 카드 추천해줘",
        "최근 유희왕 OCG 대회 티어 덱과 금제 동향 알려줘",
        "최근 유희왕 OCG 메타에서 무덤의 지명자·증식의 G 채용 추세와 체인 판정 주의점 알려줘",
        "포켓몬 카드 리자몽 ex 덱 시너지 알려줘",
    ]
    row1 = st.columns(2)
    row2 = st.columns(2)
    for col, prompt_text in zip([*row1, *row2], example_prompts):
        if col.button(prompt_text, use_container_width=True):
            st.session_state.pending_prompt = prompt_text

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("path_summary"):
                st.caption(msg["path_summary"])
            if msg.get("steps"):
                with st.expander("🔄 에이전트 실행 단계 요약", expanded=False):
                    st.json(msg["steps"])
            if msg.get("docs"):
                _render_docs_expander(msg["docs"])

    with st.form("tcg_chat_form", clear_on_submit=True):
        form_col1, form_col2 = st.columns([5, 1])
        user_text = form_col1.text_input(
            "질문 입력",
            placeholder="유희왕 덱 시너지, 최신 대회 메타, 룰 판정에 대해 질문해 보세요...",
            label_visibility="collapsed",
        )
        submitted = form_col2.form_submit_button("질문 전송", use_container_width=True)

    active_prompt = (user_text.strip() if submitted and user_text.strip() else None) or st.session_state.pending_prompt
    if st.session_state.pending_prompt:
        st.session_state.pending_prompt = None

    if active_prompt:
        st.session_state.messages.append({"role": "user", "content": active_prompt})
        with st.chat_message("user"):
            st.markdown(active_prompt)

        with st.chat_message("assistant"):
            retriever_fn, current_chunks = (
                _build_runtime_retriever(api_key, top_k) if api_key else ((lambda _q, _f=None: []), 0)
            )
            if not api_key:
                error_msg = "OpenAI API Key가 없어 답변을 생성할 수 없습니다. 사이드바에 키를 입력해 주세요."
                st.error(error_msg)
                st.session_state.messages.append({"role": "assistant", "content": error_msg})
            elif selected_stage in (1, 2) and current_chunks == 0:
                error_msg = "벡터 DB가 비어 있습니다. 사이드바에서 '2. 벡터 DB 인덱스 구축 / 갱신'을 먼저 실행해 주세요."
                st.error(error_msg)
                st.session_state.messages.append({"role": "assistant", "content": error_msg})
            else:
                try:
                    llm = ChatOpenAI(api_key=api_key, model=chat_model, temperature=0)
                    if selected_stage == 3:
                        web_client = WebSearchClient(
                            tavily_api_key=tavily_api_key,
                            max_results=web_max_results,
                        )
                        graph = build_stage3_graph(
                            retriever_fn=retriever_fn,
                            web_search_fn=web_client.search,
                            llm=llm,
                        )
                    elif selected_stage == 2:
                        graph = build_stage2_graph(retriever_fn=retriever_fn, llm=llm)
                    else:
                        graph = build_stage1_graph(retriever_fn=retriever_fn, llm=llm)

                    initial_state = {
                        "question": active_prompt,
                        "original_question": active_prompt,
                        "documents": [],
                        "retry_count": 0,
                        "max_retries": max_retries,
                        "generation": "",
                        "filters": runtime_filters,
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
                        stage=selected_stage,
                        tags=["streamlit-chat"],
                        metadata={"model": chat_model},
                    )

                    final_generation = ""
                    final_docs = []
                    collected_steps: list[dict] = []
                    final_query = active_prompt
                    final_retry_count = 0
                    final_route = "vectorstore"
                    actual_fallback = False

                    status_title = {
                        3: "LangGraph Stage 3 Multi-Tool Agentic RAG 실행 중...",
                        2: "LangGraph Stage 2 Agentic RAG 실행 중...",
                        1: "LangGraph Stage 1 선형 RAG 실행 중...",
                    }[selected_stage]

                    started = time.perf_counter()
                    with st.status(status_title, expanded=True) as status:
                        for event in graph.stream(
                            initial_state,
                            stream_mode="updates",
                            config=run_config,
                        ):
                            for node_name, node_output in event.items():
                                if "steps" in node_output and node_output["steps"]:
                                    collected_steps = node_output["steps"]
                                    latest_step = collected_steps[-1]
                                else:
                                    latest_step = {}

                                if node_name == "route_query":
                                    final_route = node_output.get("route", "vectorstore")
                                    route_reason = node_output.get("route_reason", "")
                                    search_q = node_output.get("question", final_query)
                                    final_query = search_q
                                    st.write(
                                        f"🧭 **route_query**: `{final_route}` 선택 — {route_reason} "
                                        f"(검색 질의: `{search_q}`)"
                                    )
                                elif node_name == "retrieve":
                                    docs = node_output.get("documents", [])
                                    final_docs = docs
                                    attempt = latest_step.get("attempt", 1)
                                    q = latest_step.get("query", final_query)
                                    final_query = q
                                    st.write(
                                        f"📥 **retrieve (#{attempt})**: `{q}` → 벡터 DB {len(docs)}건 검색"
                                    )
                                elif node_name == "web_search":
                                    docs = node_output.get("documents", [])
                                    final_docs = docs
                                    attempt = latest_step.get("attempt", 1)
                                    q = latest_step.get("query", final_query)
                                    final_query = q
                                    st.write(
                                        f"🌐 **web_search (#{attempt})**: `{q}` → 웹 검색 {len(docs)}건 수집"
                                    )
                                elif node_name == "hybrid_retrieve":
                                    docs = node_output.get("documents", [])
                                    final_docs = docs
                                    attempt = latest_step.get("attempt", 1)
                                    q = latest_step.get("query", final_query)
                                    final_query = q
                                    vec_cnt = latest_step.get("vector_count", 0)
                                    web_cnt = latest_step.get("web_count", 0)
                                    st.write(
                                        f"🔀 **hybrid_retrieve (#{attempt})**: `{q}` → "
                                        f"벡터 {vec_cnt}건 + 웹 {web_cnt}건 병합"
                                    )
                                elif node_name == "grade_documents":
                                    if "documents" in node_output:
                                        final_docs = node_output["documents"]
                                    grade = node_output.get("grade_result", "no")
                                    reason = node_output.get("grade_reason", "")
                                    rel_cnt = latest_step.get("relevant_count", len(final_docs))
                                    total_cnt = latest_step.get("total_docs", len(final_docs))
                                    icon = "✅" if grade == "yes" else "❌"
                                    st.write(
                                        f"{icon} **grade_documents**: `{grade}` "
                                        f"(유효 근거 {rel_cnt}/{total_cnt}건) — {reason}"
                                    )
                                elif node_name == "rewrite":
                                    final_retry_count = node_output.get(
                                        "retry_count", final_retry_count + 1
                                    )
                                    from_q = latest_step.get("from_query", "")
                                    to_q = node_output.get(
                                        "question", latest_step.get("to_query", "")
                                    )
                                    final_query = to_q
                                    terms = latest_step.get("replaced_terms") or []
                                    term_badge = f" | 치환: {', '.join(terms)}" if terms else ""
                                    st.write(
                                        f"✏️ **rewrite (재시도 {final_retry_count}/{max_retries})**: "
                                        f"`{from_q}` → **`{to_q}`**{term_badge}"
                                    )
                                elif node_name == "generate":
                                    final_generation = node_output.get("generation", "")
                                    st.write("✍️ **generate**: 시너지 & 룰 판정 리포트 생성 완료")
                                elif node_name == "fallback":
                                    final_generation = node_output.get("generation", "")
                                    actual_fallback = True
                                    st.write("🛑 **fallback**: 재검색 상한 도달 — 환각 방지를 위해 안전 종료")

                        status.update(label="분석 완료!", state="complete", expanded=False)

                    latency_ms = round((time.perf_counter() - started) * 1000.0, 1)
                    st.markdown(final_generation)

                    path_str = format_execution_path(collected_steps)
                    path_summary = (
                        f"🧭 실행 경로: `{path_str}` | 재검색: `{final_retry_count}`회 | "
                        f"지연: `{latency_ms}ms` | 최종 검색 질의: `{final_query}`"
                    )
                    st.caption(path_summary)

                    trace_store.append(
                        {
                            "source": "chat",
                            "stage": selected_stage,
                            "route": final_route if selected_stage == 3 else "vectorstore",
                            "question": active_prompt,
                            "final_query": final_query,
                            "execution_path": path_str,
                            "retry_count": final_retry_count,
                            "doc_count": len(final_docs),
                            "insufficient_evidence": actual_fallback,
                            "latency_ms": latency_ms,
                            "langsmith_active": ls_status["active"],
                        }
                    )

                    serialized_docs = [
                        {
                            "title": (doc.metadata or {}).get("card_name")
                            or (doc.metadata or {}).get("title")
                            or "문서",
                            "source_type": (doc.metadata or {}).get("source_type", "unknown"),
                            "chunk_type": (doc.metadata or {}).get("chunk_type", ""),
                            "ban_ocg": (doc.metadata or {}).get("ban_ocg", ""),
                            "url": (doc.metadata or {}).get("url", ""),
                            "content": doc.page_content,
                        }
                        for doc in final_docs
                    ]
                    _render_docs_expander(serialized_docs)

                    st.session_state.messages.append(
                        {
                            "role": "assistant",
                            "content": final_generation,
                            "path_summary": path_summary,
                            "docs": serialized_docs,
                            "steps": collected_steps,
                        }
                    )
                except Exception as exc:
                    err_text = f"실행 중 오류가 발생했습니다: {exc}"
                    st.error(err_text)
                    st.session_state.messages.append({"role": "assistant", "content": err_text})

with tab_benchmark:
    st.subheader("📊 Stage 1 · 2 · 3 정량 벤치마크 비교")
    st.caption(
        "은어 재작성(slang_rewrite), 공식 재정(ruling_exact), 실시간 메타(live_meta), "
        "도메인 외 안전 종료(out_of_domain) 12문항 평가셋으로 Stage별 성능을 정량 비교합니다."
    )

    all_cases = load_benchmark_cases(benchmark_path) if benchmark_path.exists() else []
    with st.expander(f"📋 평가셋 미리보기 ({len(all_cases)}문항)", expanded=False):
        if all_cases:
            st.dataframe(
                pd.DataFrame([c.model_dump() for c in all_cases]),
                use_container_width=True,
                hide_index=True,
            )

    b_col1, b_col2 = st.columns([2, 2])
    bench_stages = b_col1.multiselect(
        "비교할 Stage 선택",
        options=[1, 2, 3],
        default=[1, 2, 3],
        format_func=lambda s: f"Stage {s}",
    )
    bench_scope = b_col2.radio(
        "실행 범위",
        options=["빠른 비교 (카테고리별 1문항 · 4건)", "전체 평가셋 (12건)"],
        index=0,
    )
    per_cat_limit = 1 if bench_scope.startswith("빠른") else None

    if st.button("🚀 벤치마크 실행", type="primary", use_container_width=False):
        if not api_key:
            st.error("벤치마크 실행을 위해 사이드바에 OpenAI API Key를 입력해 주세요.")
        elif not bench_stages:
            st.warning("최소 1개 이상의 Stage를 선택해 주세요.")
        else:
            run_cases = load_benchmark_cases(benchmark_path, per_category_limit=per_cat_limit)
            retriever_fn, current_chunks = _build_runtime_retriever(api_key, top_k)
            if current_chunks == 0:
                st.warning("벡터 DB가 비어 있어 벡터 검색 결과는 0건으로 실행됩니다. 먼저 인덱스를 구축하는 것을 권장합니다.")

            llm = ChatOpenAI(api_key=api_key, model=chat_model, temperature=0)
            web_client = WebSearchClient(
                tavily_api_key=tavily_api_key,
                max_results=web_max_results,
            )

            total_steps = len(bench_stages) * len(run_cases)
            progress_bar = st.progress(0, text="벤치마크 준비 중...")
            completed = 0
            collected_results: list[EvalResult] = []

            for stage in sorted(bench_stages):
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
                )
                collected_results.extend(stage_res)
                completed += len(run_cases)
                progress_bar.progress(min(completed / max(total_steps, 1), 1.0))

            summaries = summarize_results(collected_results)
            save_report(collected_results, summaries, report_path)
            progress_bar.empty()
            st.success(f"벤치마크 완료! 리포트를 저장했습니다: `{report_path.name}`")
            st.rerun()

    saved_report = load_report(report_path)
    if saved_report:
        st.caption(f"최근 리포트 생성 시각(UTC): `{saved_report.get('generated_at', '')}`")
        summary_rows = []
        chart_rows = []
        for stage_key in sorted(saved_report.get("summaries", {}).keys(), key=int):
            s = saved_report["summaries"][stage_key]
            summary_rows.append(
                {
                    "Stage": f"Stage {s['stage']}",
                    "문항 수": s["total_cases"],
                    "전체 통과율(%)": round(s["pass_rate"] * 100, 1),
                    "키워드 적중률(%)": round(s["avg_keyword_hit_rate"] * 100, 1),
                    "환각 방지율(%)": round(s["hallucination_guard_rate"] * 100, 1),
                    "라우팅 정확도(%)": (
                        round(s["route_accuracy"] * 100, 1)
                        if s.get("route_accuracy") is not None
                        else None
                    ),
                    "Rewrite 비율(%)": round(s["rewrite_rate"] * 100, 1),
                    "평균 지연(ms)": s["avg_latency_ms"],
                }
            )
            chart_rows.append(
                {
                    "Stage": f"Stage {s['stage']}",
                    "전체 통과율": round(s["pass_rate"] * 100, 1),
                    "키워드 적중률": round(s["avg_keyword_hit_rate"] * 100, 1),
                    "환각 방지율": round(s["hallucination_guard_rate"] * 100, 1),
                }
            )

        st.dataframe(pd.DataFrame(summary_rows), use_container_width=True, hide_index=True)
        if chart_rows:
            chart_df = pd.DataFrame(chart_rows).set_index("Stage")
            st.bar_chart(chart_df)

        with st.expander("🔎 문항별 상세 평가 결과", expanded=True):
            detail_df = pd.DataFrame(saved_report.get("results", []))
            if not detail_df.empty:
                cols = [
                    "stage",
                    "case_id",
                    "category",
                    "passed",
                    "actual_route",
                    "keyword_hit_rate",
                    "actual_fallback",
                    "retry_count",
                    "latency_ms",
                    "execution_path",
                ]
                available_cols = [c for c in cols if c in detail_df.columns]
                st.dataframe(detail_df[available_cols], use_container_width=True, hide_index=True)
    else:
        st.info("아직 저장된 벤치마크 리포트가 없습니다. 위에서 **🚀 벤치마크 실행** 버튼을 눌러 비교 결과를 확인해 보세요.")

with tab_traces:
    st.subheader("🔍 로컬 실행 트레이스 로그")
    st.caption(
        "LangSmith API Key 유무와 관계없이 모든 채팅·벤치마크 실행 경로가 `data/traces/runs.jsonl`에 기록됩니다."
    )

    recent_traces = trace_store.load_recent(limit=50)
    if recent_traces:
        total_runs = len(recent_traces)
        avg_lat = round(
            sum(float(r.get("latency_ms", 0.0)) for r in recent_traces) / total_runs, 1
        )
        rewrite_runs = sum(1 for r in recent_traces if int(r.get("retry_count", 0)) > 0)
        fallback_runs = sum(1 for r in recent_traces if r.get("insufficient_evidence"))

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("최근 기록 수", f"{total_runs}건")
        m2.metric("평균 지연시간", f"{avg_lat} ms")
        m3.metric("Rewrite 발동률", f"{(rewrite_runs / total_runs) * 100:.1f}%")
        m4.metric("안전 종료(Fallback)", f"{fallback_runs}건")

        trace_df = pd.DataFrame(recent_traces)
        display_cols = [
            "timestamp",
            "source",
            "stage",
            "route",
            "retry_count",
            "insufficient_evidence",
            "latency_ms",
            "execution_path",
            "question",
        ]
        present_cols = [c for c in display_cols if c in trace_df.columns]
        st.dataframe(trace_df[present_cols], use_container_width=True, hide_index=True)

        if st.button("🗑️ 트레이스 로그 비우기"):
            trace_store.clear()
            st.success("로컬 트레이스 로그를 초기화했습니다.")
            st.rerun()
    else:
        st.info("아직 기록된 실행 트레이스가 없습니다. 채팅이나 벤치마크를 실행하면 여기에 표시됩니다.")
