from __future__ import annotations

import time
import uuid
from typing import Any

import streamlit as st
from langchain_openai import ChatOpenAI

from src.config import Settings, resolve_fast_model
from src.games import GameProfile, get_game_profile
from src.graph.workflow import (
    build_stage1_graph,
    build_stage2_graph,
    build_stage3_graph,
)
from src.ingestion.optcg import OPTCGClient
from src.ingestion.scryfall import ScryfallClient
from src.ingestion.tcgdex import TCGdexClient
from src.ingestion.ygoprodeck import YGOPRODeckClient
from src.observability.tracing import (
    TokenUsageCallbackHandler,
    build_run_config,
    format_execution_path,
)
from src.retrieval.web_search import WebSearchClient
from src.ui.demo_data import get_demo_scenarios, hydrate_demo_scenario
from src.ui.runtime import (
    build_dynamic_followups,
    build_runtime_retriever,
    format_banlist_badge,
    format_legality_badge,
    get_app_settings,
    get_runtime_trace_store,
    load_catalog_data,
    serialize_documents,
    step_to_timeline_item,
)


def _on_feedback_change(msg_id: str, trace_id: str | None) -> None:
    if not trace_id:
        return
    rating = st.session_state.get(f"feedback_{msg_id}")
    app_settings = st.session_state.get("app_settings") or get_app_settings()
    get_runtime_trace_store(app_settings, st.session_state).update_feedback(trace_id, rating)


def _render_card_gallery(docs: list[dict[str, Any]]) -> None:
    featured: list[dict[str, Any]] = []
    seen_titles: set[str] = set()
    for doc_info in docs:
        img_url = str(doc_info.get("image_url") or "").strip()
        title = str(doc_info.get("title") or "").strip()
        if img_url and title and title not in seen_titles:
            seen_titles.add(title)
            featured.append(doc_info)
        if len(featured) >= 4:
            break

    if not featured:
        return

    st.caption("인용된 핵심 카드")
    cols = st.columns(len(featured), vertical_alignment="top")
    for col, card in zip(cols, featured):
        with col:
            with st.container(border=True):
                st.image(
                    card["image_url"],
                    alt=f"{card['title']} 공식 카드 일러스트",
                    width="stretch",
                )
                st.markdown(f"**{card['title']}**")
                if card.get("game") == "mtg":
                    if card.get("mana_cost"):
                        st.caption(f"마나: `{card['mana_cost']}`")
                    if card.get("legal_modern"):
                        st.markdown(f"Modern {format_legality_badge(card['legal_modern'])}")
                elif card.get("game") == "pokemon":
                    if card.get("hp"):
                        st.caption(f"HP {card['hp']} · Reg `{card.get('regulation_mark') or '-'}`")
                    if card.get("legal_standard"):
                        st.markdown(f"Standard {format_legality_badge(card['legal_standard'])}")
                elif card.get("game") == "onepiece":
                    if card.get("power") or card.get("counter"):
                        st.caption(f"Cost {card.get('cost', 0)} · Power {card.get('power', 0)} · +{card.get('counter', 0)}")
                    if card.get("ban_status"):
                        st.markdown(f"OPCG {format_banlist_badge(card['ban_status'])}")
                elif card.get("ban_ocg"):
                    st.markdown(f"OCG {format_banlist_badge(card['ban_ocg'])}")


def _render_evidence_expander(docs: list[dict[str, Any]]) -> None:
    with st.expander(f"검색된 카드·재정·웹 근거 ({len(docs)}건)", icon=":material/menu_book:", expanded=False):
        for idx, doc_info in enumerate(docs, start=1):
            with st.container(border=True):
                image_url = str(doc_info.get("image_url") or "").strip()
                if image_url:
                    img_col, body_col = st.columns([1, 4], vertical_alignment="top")
                    with img_col:
                        st.image(
                            image_url,
                            alt=f"{doc_info['title']} 공식 카드 일러스트",
                            width="stretch",
                        )
                else:
                    body_col = st.container()

                with body_col:
                    badges: list[str] = [f"`:{doc_info['source_type']}/{doc_info['chunk_type']}`"]
                    if doc_info.get("game") == "mtg":
                        if doc_info.get("mana_cost"):
                            badges.append(f"`{doc_info['mana_cost']}`")
                        if doc_info.get("legal_modern"):
                            badges.append(f"Modern {format_legality_badge(doc_info['legal_modern'])}")
                        if doc_info.get("legal_commander"):
                            badges.append(f"EDH {format_legality_badge(doc_info['legal_commander'])}")
                    elif doc_info.get("game") == "pokemon":
                        if doc_info.get("hp"):
                            badges.append(f"`HP {doc_info['hp']}`")
                        if doc_info.get("regulation_mark"):
                            badges.append(f"`Reg {doc_info['regulation_mark']}`")
                        if doc_info.get("legal_standard"):
                            badges.append(f"Standard {format_legality_badge(doc_info['legal_standard'])}")
                    elif doc_info.get("game") == "onepiece":
                        if doc_info.get("card_id"):
                            badges.append(f"`{doc_info['card_id']}`")
                        if doc_info.get("power") or doc_info.get("counter"):
                            badges.append(f"`Cost {doc_info.get('cost', 0)} / Power {doc_info.get('power', 0)} / +{doc_info.get('counter', 0)}`")
                        if doc_info.get("ban_status"):
                            badges.append(format_banlist_badge(doc_info["ban_status"]))
                    elif doc_info.get("ban_ocg"):
                        badges.append(f"OCG {format_banlist_badge(doc_info['ban_ocg'])}")
                    if doc_info.get("rrf_score") is not None:
                        badges.append(f":blue-badge[RRF {doc_info['rrf_score']}]")
                    st.markdown(f"**[{idx}] {doc_info['title']}**  " + " ".join(badges))
                    if doc_info.get("url"):
                        st.caption(f"출처: {doc_info['url']}")
                    st.text(doc_info["content"])


def _render_history_message(msg: dict[str, Any]) -> None:
    with st.chat_message(msg["role"]):
        if msg["role"] == "assistant" and msg.get("timeline_steps"):
            elapsed = msg.get("elapsed_sec", 0.0)
            compact_label = f"에이전트 추론 완료 ({elapsed:.1f}초 · {len(msg['timeline_steps'])}단계)"
            with st.status(compact_label, type="compact", state="complete"):
                for step in msg["timeline_steps"]:
                    with st.status(step["label"], type="step", state="complete"):
                        st.markdown(step["detail"])

        st.markdown(msg["content"])

        if msg.get("path_summary"):
            st.caption(msg["path_summary"])

        if msg["role"] == "assistant":
            msg_id = msg.get("id") or uuid.uuid4().hex
            st.feedback(
                "thumbs",
                key=f"feedback_{msg_id}",
                persist_state="session",
                on_change=_on_feedback_change,
                args=(msg_id, msg.get("trace_id")),
            )

        if msg.get("docs"):
            _render_card_gallery(msg["docs"])
            _render_evidence_expander(msg["docs"])


def _retry_last_prompt() -> None:
    st.session_state.retry_last_prompt = True


settings: Settings = st.session_state.get("app_settings") or get_app_settings()
cfg: dict[str, Any] = st.session_state.get("runtime_cfg") or {}
game_id: str = cfg.get("game_id", "yugioh")
game_profile: GameProfile = cfg.get("game_profile") or get_game_profile(game_id)
game_raw_dir = cfg.get("game_raw_dir") or game_profile.resolve_raw_dir(settings)
selected_stage: int = cfg.get("selected_stage", 3)
max_retries: int = cfg.get("max_retries", 2)
chat_model: str = cfg.get("chat_model", settings.chat_model)
top_k: int = cfg.get("top_k", settings.retrieval_k)
runtime_filters: dict[str, Any] = cfg.get("runtime_filters", {})
use_hybrid: bool = cfg.get("use_hybrid", True)
use_model_tiering: bool = cfg.get("use_model_tiering", True)
enable_live_card_api: bool = cfg.get("enable_live_card_api", True)
api_key: str = cfg.get("api_key", "")
tavily_api_key: str = cfg.get("tavily_api_key", "")
web_max_results: int = cfg.get("web_max_results", settings.web_search_max_results)
ls_status: dict[str, Any] = cfg.get("ls_status", {"active": False})
chunk_count: int = cfg.get("chunk_count", 0)

trace_store = get_runtime_trace_store(settings, st.session_state)
catalog_cards, _, _ = load_catalog_data(str(game_raw_dir), game_id=game_id)

st.title(game_profile.subtitle, icon=":material/chat:")
st.caption(
    f"완전 격리된 `{game_profile.short_label}` 모드 · LangGraph Multi-Tool Agentic RAG · "
    "한국어/영문 BM25 + 벡터 하이브리드 검색"
)

fast_model = resolve_fast_model(chat_model)
game_badge = f":blue-badge[{game_profile.short_label}]"
mode_badge = f":violet-badge[Stage {selected_stage}]"
hybrid_badge = ":green-badge[BM25 + Vector RRF]" if use_hybrid else ":gray-badge[Vector Only]"
index_badge = f":blue-badge[Chroma {chunk_count} 청크]"
tier_badge = (
    f":orange-badge[Tiered: {fast_model} + {chat_model}]"
    if use_model_tiering and fast_model != chat_model
    else f":gray-badge[Model: {chat_model}]"
)
st.markdown(f"{game_badge} {mode_badge} {hybrid_badge} {index_badge} {tier_badge}")

if not api_key:
    with st.container(horizontal=True, vertical_alignment="center"):
        st.info(
            "OpenAI API Key 없이도 아래 **데모 리플레이 시나리오**, **4개 TCG 덱 분석기**, **체인·스택·배틀 시뮬레이터**, "
            "**카드 DB 탐색**을 무료로 사용할 수 있습니다. 실시간 AI 채팅은 왼쪽 사이드바의 **내 OpenAI API Key (BYOK)**에 "
            "본인 키를 입력하면 즉시 활성화됩니다.",
            title="무료 데모 & 본인 키(BYOK) 안내",
            icon=":material/play_circle:",
        )
if chunk_count == 0 and api_key:
    st.info(
        "로컬 ChromaDB 벡터 인덱스가 아직 구축되지 않았습니다. 하이브리드 BM25 검색은 즉시 동작하며, "
        "의미 기반 벡터 검색까지 활성화하려면 **카드 DB & 아키텍처** 페이지에서 인덱스를 구축하세요.",
        title="벡터 DB 미구축 안내",
        icon=":material/info:",
    )

chats: dict[str, list[dict[str, Any]]] = st.session_state.chats
active_chat_id: str = st.session_state.active_chat_id
messages: list[dict[str, Any]] = chats.setdefault(active_chat_id, [])

followup_slot = st.bottom.empty()
prompt = st.chat_input(
    game_profile.chat_placeholder,
    submit_mode="stop",
    key=f"chat_input_{game_id}_{active_chat_id}",
)

pending_prompt = st.session_state.pop("pending_chat_prompt", None)
if pending_prompt and not prompt:
    prompt = str(pending_prompt)

starter_suggestions = game_profile.starter_suggestions
demo_scenarios = get_demo_scenarios(game_id)

selected_demo_key: str | None = None
if not messages and not prompt:
    suggestions_slot = st.empty()
    if api_key:
        selected_chip = suggestions_slot.pills(
            "추천 질문 시나리오",
            list(starter_suggestions.keys()),
            label_visibility="collapsed",
            key=f"starter_pills_{game_id}_{active_chat_id}",
        )
        if selected_chip:
            prompt = starter_suggestions[selected_chip]
    else:
        with suggestions_slot.container():
            st.caption(f"API 키 없이 바로 실행하는 {game_profile.short_label} 데모 리플레이 시나리오:")
            selected_demo_key = st.pills(
                "데모 리플레이 시나리오",
                list(demo_scenarios.keys()),
                label_visibility="collapsed",
                key=f"demo_pills_{game_id}_{active_chat_id}",
            )
    if prompt or selected_demo_key:
        suggestions_slot.empty()

stopped = bool(messages) and messages[-1]["role"] == "user"
retrying = (not prompt) and stopped and st.session_state.pop("retry_last_prompt", False)
if retrying:
    prompt = messages[-1]["content"]

for msg in messages:
    _render_history_message(msg)

if not prompt and stopped:
    with st.chat_message("assistant"):
        st.caption("이전 응답 생성이 중단되었습니다.")
        st.button(
            "다시 시도",
            icon=":material/refresh:",
            type="tertiary",
            on_click=_retry_last_prompt,
            key=f"retry_btn_{active_chat_id}",
        )

last_followups: dict[str, str] = (
    messages[-1].get("followups", {}) if messages and messages[-1]["role"] == "assistant" else {}
)
if not prompt and not selected_demo_key and last_followups:
    followup_key = f"followup_{messages[-1]['id']}"
    if picked_followup := st.session_state.get(followup_key):
        prompt = last_followups[picked_followup]
    else:
        with followup_slot.container():
            st.pills(
                "후속 질문 추천",
                list(last_followups.keys()),
                label_visibility="collapsed",
                wrap=False,
                key=followup_key,
            )

if selected_demo_key:
    scenario = hydrate_demo_scenario(selected_demo_key, catalog_cards, game_id=game_id)
    messages.append({"id": uuid.uuid4().hex, "role": "user", "content": scenario["question"]})
    trace_entry = trace_store.append(
        {
            "game": game_id,
            "source": "demo_replay",
            "stage": 3,
            "route": scenario["route"],
            "question": scenario["question"],
            "final_query": scenario["question"],
            "execution_path": scenario["path_summary"],
            "retry_count": 1 if scenario["route"] == "vectorstore" else 0,
            "doc_count": len(scenario["docs"]),
            "insufficient_evidence": scenario["actual_fallback"],
            "latency_ms": round(scenario["elapsed_sec"] * 1000.0, 1),
            "input_tokens": 0,
            "output_tokens": 0,
            "total_tokens": 0,
            "estimated_cost_usd": 0.0,
            "hybrid": True,
            "langsmith_active": False,
        }
    )
    messages.append(
        {
            "id": uuid.uuid4().hex,
            "trace_id": trace_entry.get("trace_id"),
            "role": "assistant",
            "content": scenario["answer"],
            "path_summary": scenario["path_summary"],
            "docs": scenario["docs"],
            "timeline_steps": scenario["timeline_steps"],
            "elapsed_sec": scenario["elapsed_sec"],
            "followups": build_dynamic_followups(
                scenario["docs"],
                route=scenario["route"],
                actual_fallback=scenario["actual_fallback"],
                game_id=game_id,
            )
            if api_key
            else {},
        }
    )
    chats[active_chat_id] = chats.pop(active_chat_id)
    st.rerun()

if prompt:
    if not retrying:
        prior_history = [
            {"role": m["role"], "content": m["content"]}
            for m in messages[-6:]
            if m.get("role") in ("user", "assistant")
        ]
        messages.append({"id": uuid.uuid4().hex, "role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
    else:
        prior_history = [
            {"role": m["role"], "content": m["content"]}
            for m in messages[:-1][-6:]
            if m.get("role") in ("user", "assistant")
        ]

    with st.chat_message("assistant"):
        if not api_key:
            error_msg = (
                "OpenAI API Key가 없어 실시간 답변을 생성할 수 없습니다. "
                "사이드바에서 키를 입력하거나 새 대화에서 **데모 리플레이 시나리오**를 선택해 보세요."
            )
            st.error(error_msg, title="API Key 누락", icon=":material/error:")
            messages.append({"id": uuid.uuid4().hex, "role": "assistant", "content": error_msg})
        else:
            retriever_fn, current_chunks = build_runtime_retriever(
                settings=settings,
                api_key=api_key,
                k=top_k,
                use_hybrid=use_hybrid,
                game_id=game_id,
            )
            if selected_stage in (1, 2) and current_chunks == 0 and not use_hybrid:
                error_msg = "벡터 DB가 비어 있습니다. 카드 DB 페이지에서 인덱스를 구축하거나 하이브리드 검색을 활성화해 주세요."
                st.error(error_msg, title="검색 인덱스 없음", icon=":material/error:")
                messages.append({"id": uuid.uuid4().hex, "role": "assistant", "content": error_msg})
            else:
                try:
                    llm = ChatOpenAI(
                        api_key=api_key,
                        model=chat_model,
                        temperature=0,
                        stream_usage=True,
                    )
                    fast_llm = (
                        ChatOpenAI(api_key=api_key, model=fast_model, temperature=0)
                        if use_model_tiering and fast_model != chat_model
                        else None
                    )
                    custom_glossary = st.session_state.get("custom_glossary") or None
                    if enable_live_card_api:
                        if game_id == "mtg":
                            card_lookup_fn = ScryfallClient(timeout=6).lookup_cards_live
                        elif game_id == "pokemon":
                            card_lookup_fn = TCGdexClient(timeout=6).lookup_cards_live
                        elif game_id == "onepiece":
                            card_lookup_fn = OPTCGClient(timeout=6).lookup_cards_live
                        else:
                            card_lookup_fn = YGOPRODeckClient(timeout=6).lookup_cards_live
                    else:
                        card_lookup_fn = None

                    if selected_stage == 3:
                        web_client = WebSearchClient(
                            tavily_api_key=tavily_api_key,
                            max_results=web_max_results,
                        )
                        graph = build_stage3_graph(
                            retriever_fn=retriever_fn,
                            web_search_fn=web_client.search,
                            llm=llm,
                            router_llm=fast_llm,
                            grader_llm=fast_llm,
                            rewriter_llm=fast_llm,
                            card_lookup_fn=card_lookup_fn,
                            extra_glossary=custom_glossary,
                            game_profile=game_profile,
                        )
                    elif selected_stage == 2:
                        graph = build_stage2_graph(
                            retriever_fn=retriever_fn,
                            llm=llm,
                            grader_llm=fast_llm,
                            rewriter_llm=fast_llm,
                            card_lookup_fn=card_lookup_fn,
                            extra_glossary=custom_glossary,
                            game_profile=game_profile,
                        )
                    else:
                        graph = build_stage1_graph(
                            retriever_fn=retriever_fn,
                            llm=llm,
                            game_profile=game_profile,
                        )

                    token_handler = TokenUsageCallbackHandler()
                    initial_state = {
                        "question": prompt,
                        "original_question": prompt,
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
                        "chat_history": prior_history,
                    }
                    run_config = build_run_config(
                        stage=selected_stage,
                        tags=["streamlit-chat", game_id, "hybrid" if use_hybrid else "vector"],
                        metadata={
                            "game": game_id,
                            "model": chat_model,
                            "fast_model": fast_model,
                            "hybrid": use_hybrid,
                        },
                        callbacks=[token_handler],
                    )

                    final_generation = ""
                    streamed_chunks: list[str] = []
                    final_docs = []
                    collected_steps: list[dict[str, Any]] = []
                    timeline_items: list[dict[str, str]] = []
                    final_query = prompt
                    final_retry_count = 0
                    final_route = "vectorstore"
                    actual_fallback = False

                    started = time.perf_counter()
                    thinking = st.status(":shimmer[에이전트 추론 및 검색 중...]", type="compact")
                    answer_placeholder = st.empty()

                    for mode, payload in graph.stream(
                        initial_state,
                        stream_mode=["updates", "messages"],
                        config=run_config,
                    ):
                        if mode == "messages":
                            msg_chunk, chunk_meta = payload
                            if chunk_meta.get("langgraph_node") == "generate":
                                token_text = getattr(msg_chunk, "content", "")
                                if isinstance(token_text, str) and token_text:
                                    streamed_chunks.append(token_text)
                                    answer_placeholder.markdown("".join(streamed_chunks) + " ▍")
                        elif mode == "updates":
                            for node_name, node_output in payload.items():
                                if "steps" in node_output and node_output["steps"]:
                                    collected_steps = node_output["steps"]
                                    latest_step = collected_steps[-1]
                                else:
                                    latest_step = {}

                                if node_name == "route_query":
                                    final_route = node_output.get("route", "vectorstore")
                                    final_query = node_output.get("question", final_query)
                                elif node_name in ("retrieve", "web_search", "hybrid_retrieve"):
                                    final_docs = node_output.get("documents", [])
                                    final_query = latest_step.get("query", final_query)
                                elif node_name == "grade_documents" and "documents" in node_output:
                                    final_docs = node_output["documents"]
                                elif node_name == "rewrite":
                                    final_retry_count = node_output.get("retry_count", final_retry_count + 1)
                                    final_query = node_output.get("question", final_query)
                                elif node_name == "generate":
                                    final_generation = node_output.get("generation", "")
                                elif node_name == "fallback":
                                    final_generation = node_output.get("generation", "")
                                    actual_fallback = True

                                step_label, step_detail = step_to_timeline_item(
                                    node_name=node_name,
                                    node_output=node_output,
                                    latest_step=latest_step,
                                    max_retries=max_retries,
                                    live_api_label=game_profile.live_api_name,
                                )
                                timeline_items.append({"label": step_label, "detail": step_detail})
                                step_box = thinking.status(step_label, type="step", state="complete")
                                step_box.markdown(step_detail)

                    elapsed_sec = round(time.perf_counter() - started, 1)
                    thinking.update(
                        label=f"에이전트 추론 완료 ({elapsed_sec:.1f}초 · {len(timeline_items)}단계)",
                        state="complete",
                    )

                    rendered_answer = final_generation or "".join(streamed_chunks)
                    answer_placeholder.markdown(rendered_answer)

                    latency_ms = round(elapsed_sec * 1000.0, 1)
                    usage_summary = token_handler.summary(model=chat_model)
                    path_str = format_execution_path(collected_steps)
                    path_summary = (
                        f"경로: `{path_str}` · 재검색: `{final_retry_count}`회 · "
                        f"지연: `{latency_ms}ms` · 토큰: `{usage_summary['total_tokens']}` "
                        f"(`\\${usage_summary['estimated_cost_usd']:.5f}`)"
                    )
                    st.caption(path_summary)

                    trace_entry = trace_store.append(
                        {
                            "game": game_id,
                            "source": "chat",
                            "stage": selected_stage,
                            "route": final_route if selected_stage == 3 else "vectorstore",
                            "question": prompt,
                            "final_query": final_query,
                            "execution_path": path_str,
                            "retry_count": final_retry_count,
                            "doc_count": len(final_docs),
                            "insufficient_evidence": actual_fallback,
                            "latency_ms": latency_ms,
                            "input_tokens": usage_summary["input_tokens"],
                            "output_tokens": usage_summary["output_tokens"],
                            "total_tokens": usage_summary["total_tokens"],
                            "estimated_cost_usd": usage_summary["estimated_cost_usd"],
                            "hybrid": use_hybrid,
                            "langsmith_active": ls_status["active"],
                        }
                    )

                    serialized_docs = serialize_documents(final_docs)
                    if serialized_docs:
                        _render_card_gallery(serialized_docs)
                        _render_evidence_expander(serialized_docs)

                    msg_id = uuid.uuid4().hex
                    messages.append(
                        {
                            "id": msg_id,
                            "trace_id": trace_entry.get("trace_id"),
                            "role": "assistant",
                            "content": rendered_answer,
                            "path_summary": path_summary,
                            "docs": serialized_docs,
                            "steps": collected_steps,
                            "timeline_steps": timeline_items,
                            "elapsed_sec": elapsed_sec,
                            "followups": build_dynamic_followups(
                                serialized_docs,
                                route=final_route,
                                actual_fallback=actual_fallback,
                                game_id=game_id,
                            ),
                        }
                    )
                    chats[active_chat_id] = chats.pop(active_chat_id)
                    st.rerun()
                except Exception as exc:
                    raw_err = str(exc)
                    lower_err = raw_err.lower()
                    if any(tok in lower_err for tok in ("401", "invalid_api_key", "authenticationerror", "incorrect api key")):
                        err_text = (
                            "입력하신 OpenAI API Key 인증에 실패했습니다. 사이드바의 **내 OpenAI API Key (BYOK)** 값을 "
                            "다시 확인하거나 키가 유효한지 점검해 주세요."
                        )
                    elif any(tok in lower_err for tok in ("insufficient_quota", "ratelimiterror", "429")):
                        err_text = (
                            "입력하신 OpenAI 계정의 사용량 한도(Quota) 또는 요청 속도 제한에 도달했습니다. "
                            "OpenAI Billing 설정을 확인한 뒤 다시 시도해 주세요."
                        )
                    else:
                        err_text = f"실행 중 오류가 발생했습니다: {raw_err}"
                    st.error(err_text, title="에이전트 실행 오류", icon=":material/error:")
                    messages.append({"id": uuid.uuid4().hex, "role": "assistant", "content": err_text})
