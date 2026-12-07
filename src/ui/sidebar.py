from __future__ import annotations

import uuid
from typing import Any

import streamlit as st

from src.config import Settings
from src.games import DEFAULT_GAME_ID, GAME_REGISTRY, get_game_profile
from src.observability.tracing import configure_langsmith
from src.retrieval.vectorstore import get_collection_count
from src.ui.runtime import format_chat_as_markdown


def _sync_active_game_pointers(game_id: str) -> None:
    """Point `st.session_state.chats`, `active_chat_id`, and `custom_glossary` to `game_id`."""
    chats_by_game: dict[str, dict[str, list[dict[str, Any]]]] = st.session_state.chats_by_game
    active_by_game: dict[str, str] = st.session_state.active_chat_by_game
    glossary_by_game: dict[str, dict[str, str]] = st.session_state.custom_glossary_by_game

    game_chats = chats_by_game.setdefault(game_id, {})
    if not game_chats:
        fresh_id = uuid.uuid4().hex
        game_chats[fresh_id] = []
        active_by_game[game_id] = fresh_id
    elif active_by_game.get(game_id) not in game_chats:
        active_by_game[game_id] = next(iter(game_chats))

    st.session_state.chats = game_chats
    st.session_state.active_chat_id = active_by_game[game_id]
    st.session_state.custom_glossary = glossary_by_game.setdefault(game_id, {})


def init_session_state(settings: Settings) -> None:
    """Initialize all shared Streamlit session state keys once per session with game isolation."""
    if "selected_game" not in st.session_state or st.session_state.selected_game not in GAME_REGISTRY:
        st.session_state.selected_game = DEFAULT_GAME_ID

    if "chats_by_game" not in st.session_state:
        chats_by_game: dict[str, dict[str, list[dict[str, Any]]]] = {}
        active_by_game: dict[str, str] = {}
        for gid in GAME_REGISTRY:
            fid = uuid.uuid4().hex
            chats_by_game[gid] = {fid: []}
            active_by_game[gid] = fid
        st.session_state.chats_by_game = chats_by_game
        st.session_state.active_chat_by_game = active_by_game

    if "custom_glossary_by_game" not in st.session_state:
        st.session_state.custom_glossary_by_game = {gid: {} for gid in GAME_REGISTRY}

    _sync_active_game_pointers(st.session_state.selected_game)

    defaults: dict[str, Any] = {
        "selected_stage": 3,
        "max_retries": settings.max_retries,
        "chat_model": settings.chat_model,
        "top_k": settings.retrieval_k,
        "source_filter_label": "전체",
        "use_hybrid": settings.hybrid_search_enabled,
        "use_model_tiering": True,
        "enable_live_card_api": True,
        "demo_mode": False,
        "pending_chat_prompt": None,
        "api_key": settings.openai_api_key,
        "tavily_api_key": settings.tavily_api_key,
        "web_max_results": settings.web_search_max_results,
        "langsmith_enabled": settings.langsmith_tracing,
        "langsmith_api_key": settings.langsmith_api_key,
        "langsmith_project": settings.langsmith_project,
        "retry_last_prompt": False,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def _open_chat(chat_id: str) -> None:
    gid = st.session_state.selected_game
    st.session_state.active_chat_by_game[gid] = chat_id
    st.session_state.active_chat_id = chat_id


def _new_chat() -> None:
    gid = st.session_state.selected_game
    chats = st.session_state.chats_by_game[gid]
    current_id = st.session_state.active_chat_by_game[gid]
    if chats.get(current_id):
        new_id = uuid.uuid4().hex
        chats[new_id] = []
        st.session_state.active_chat_by_game[gid] = new_id
        st.session_state.active_chat_id = new_id


def _delete_chat(chat_id: str) -> None:
    gid = st.session_state.selected_game
    chats: dict[str, list[dict[str, Any]]] = st.session_state.chats_by_game[gid]
    chats.pop(chat_id, None)
    if not chats:
        fresh_id = uuid.uuid4().hex
        chats[fresh_id] = []
        st.session_state.active_chat_by_game[gid] = fresh_id
    elif st.session_state.active_chat_by_game.get(gid) not in chats:
        st.session_state.active_chat_by_game[gid] = next(reversed(chats))
    st.session_state.active_chat_id = st.session_state.active_chat_by_game[gid]


def _clear_user_api_key() -> None:
    st.session_state.api_key = ""


_GAME_CHIP_LABELS: dict[str, str] = {
    "yugioh": "유희왕",
    "mtg": "MTG",
    "pokemon": "포켓몬",
    "onepiece": "원피스",
}


def render_sidebar(settings: Settings) -> dict[str, Any]:
    """Render shared navigation sidebar controls, game selector, recent chats, and configuration."""
    with st.sidebar:
        picked_game = st.segmented_control(
            "활성 TCG 선택 (DB·프롬프트 완전 격리)",
            options=["yugioh", "mtg", "pokemon", "onepiece"],
            format_func=lambda g: _GAME_CHIP_LABELS.get(g, g),
            default=st.session_state.selected_game,
            key="sidebar_game_selector",
            width="stretch",
        )
        active_game_id = picked_game if picked_game in GAME_REGISTRY else st.session_state.selected_game
        if active_game_id != st.session_state.selected_game:
            st.session_state.selected_game = active_game_id
            st.session_state.pending_chat_prompt = None
        _sync_active_game_pointers(active_game_id)

        profile = get_game_profile(active_game_id)
        game_raw_dir = profile.resolve_raw_dir(settings)
        game_eval_dir = profile.resolve_eval_dir(settings)
        game_collection = profile.resolve_collection_name(settings)

        chats: dict[str, list[dict[str, Any]]] = st.session_state.chats
        active_chat_id: str = st.session_state.active_chat_id

        st.subheader(profile.display_name, icon=profile.icon)
        st.button(
            "새 대화 시작",
            icon=":material/edit_square:",
            width="stretch",
            on_click=_new_chat,
            key="sidebar_new_chat",
        )

        active_messages = chats.get(active_chat_id) or []
        if active_messages:
            st.download_button(
                "현재 대화 내보내기 (.md)",
                data=format_chat_as_markdown(active_messages, game_title=profile.display_name),
                file_name=f"{profile.game_id}_coach_chat.md",
                mime="text/markdown",
                icon=":material/download:",
                width="stretch",
                key="sidebar_export_chat_md",
            )

        non_empty_chats = [(cid, msgs) for cid, msgs in reversed(list(chats.items())) if msgs]
        if non_empty_chats:
            st.caption(f"최근 대화 ({profile.short_label})")
            with st.container(gap=None):
                for cid, msgs in non_empty_chats[:8]:
                    raw_label = str(msgs[0].get("content", "새 대화")).replace("\n", " ").strip()
                    short_label = raw_label[:26] + ("…" if len(raw_label) > 26 else "")
                    with st.container(horizontal=True, vertical_alignment="center"):
                        st.button(
                            f"**{short_label}**" if cid == active_chat_id else short_label,
                            type="tertiary",
                            wrap=False,
                            width="stretch",
                            key=f"recent_chat_{active_game_id}_{cid}",
                            on_click=_open_chat,
                            args=(cid,),
                        )
                        st.button(
                            "",
                            icon=":material/delete:",
                            type="tertiary",
                            key=f"del_chat_{active_game_id}_{cid}",
                            help="이 대화 삭제",
                            on_click=_delete_chat,
                            args=(cid,),
                        )

        st.space("small")
        with st.container(border=True):
            current_key = str(st.session_state.get("api_key") or "").strip()
            if current_key:
                st.markdown(":green-badge[내 API 키 연결됨] · 실시간 AI 활성화")
            else:
                st.markdown(":orange-badge[데모 모드 · 키 미입력]")

            api_key = st.text_input(
                "내 OpenAI API Key (BYOK)",
                type="password",
                placeholder="sk-...",
                key="api_key",
            )
            clean_key = str(api_key or "").strip()
            if clean_key and not clean_key.startswith("sk-"):
                st.caption(":orange[OpenAI 키는 보통 `sk-`로 시작합니다. 올바른 키인지 확인해 주세요.]")

            if clean_key:
                st.button(
                    "키 초기화",
                    icon=":material/key_off:",
                    type="tertiary",
                    width="stretch",
                    on_click=_clear_user_api_key,
                    key="sidebar_clear_api_key",
                )
            st.caption(
                "입력한 키는 현재 브라우저 세션 메모리에만 유지되며 서버·파일에 저장되지 않습니다. "
                "[키 발급](https://platform.openai.com/api-keys)"
            )

        st.space("small")
        st.caption("에이전트 엔진 설정")
        selected_stage = st.segmented_control(
            "에이전트 단계",
            options=[1, 2, 3],
            format_func=lambda s: f"Stage {s}",
            key="selected_stage",
            width="stretch",
        )
        if selected_stage is None:
            selected_stage = 3

        use_hybrid = st.toggle(
            "BM25 + 벡터 하이브리드 검색",
            key="use_hybrid",
            help="한국어/영문 키워드 BM25와 Chroma 임베딩을 RRF로 결합합니다.",
        )

        source_filter_label = st.segmented_control(
            "벡터 검색 범위",
            options=["전체", "카드", "재정"],
            key="source_filter_label",
            width="stretch",
        )
        source_filter_map = {
            "전체": {},
            "카드": {"source_type": "card"},
            "재정": {"source_type": "ruling"},
        }
        runtime_filters = source_filter_map.get(source_filter_label or "전체", {})

        model_options = ["gpt-4o-mini", "gpt-4o", "gpt-4.1-mini", "gpt-4.1"]
        if st.session_state.chat_model not in model_options:
            model_options.insert(0, st.session_state.chat_model)
        chat_model = st.selectbox(
            "생성 및 판정 모델",
            options=model_options,
            key="chat_model",
        )

        with st.expander(
            "고급 검색 및 모델 설정",
            icon=":material/settings:",
            expanded=False,
        ):
            tavily_api_key = st.text_input(
                "Tavily API Key (선택)",
                type="password",
                placeholder="비워 두면 무료 DuckDuckGo 사용",
                key="tavily_api_key",
            )
            use_model_tiering = st.toggle(
                "경량 모델 티어링 (Router/Grader)",
                key="use_model_tiering",
                help="상위 모델(gpt-4o / gpt-4.1) 선택 시 라우터·검증·재작성은 경량 mini 모델로 분리해 지연과 비용을 줄입니다.",
            )
            enable_live_card_api = st.toggle(
                profile.live_api_label,
                key="enable_live_card_api",
                help=profile.live_api_help,
            )
            max_retries = (
                st.slider(
                    "최대 재검색 횟수",
                    min_value=1,
                    max_value=3,
                    key="max_retries",
                )
                if selected_stage >= 2
                else 0
            )
            top_k = st.slider("검색 Top-K", min_value=3, max_value=10, key="top_k")
            web_max_results = st.slider("웹 검색 결과 수", min_value=2, max_value=6, key="web_max_results")

            if settings.byok_only:
                langsmith_enabled = False
                langsmith_api_key = ""
                langsmith_project = settings.langsmith_project
                st.caption("공개 BYOK 모드에서는 전역 LangSmith 환경 추적이 비활성화됩니다.")
            else:
                langsmith_enabled = st.checkbox("LangSmith 트레이싱 활성화", key="langsmith_enabled")
                langsmith_api_key = st.text_input(
                    "LangSmith API Key",
                    type="password",
                    placeholder="lsv2_...",
                    key="langsmith_api_key",
                )
                langsmith_project = st.text_input("LangSmith 프로젝트", key="langsmith_project")

        if settings.byok_only:
            ls_status = {"active": False, "project": settings.langsmith_project}
        else:
            ls_status = configure_langsmith(
                enabled=bool(langsmith_enabled),
                api_key=str(langsmith_api_key or ""),
                project=str(langsmith_project or "tcg-agent"),
                endpoint=settings.langsmith_endpoint,
            )
        chunk_count = get_collection_count(settings.chroma_persist_dir, game_collection)
        web_backend = "Tavily" if str(tavily_api_key or "").strip() else "DuckDuckGo"
        st.caption(
            f"게임: `{profile.game_id}` · 인덱스: `{chunk_count}` 청크 · "
            f"웹: `{web_backend}` · LangSmith: `{'ON' if ls_status['active'] else 'OFF'}`"
        )

    return {
        "game_id": profile.game_id,
        "game_profile": profile,
        "game_raw_dir": game_raw_dir,
        "game_eval_dir": game_eval_dir,
        "game_collection_name": game_collection,
        "byok_only": settings.byok_only,
        "selected_stage": int(selected_stage),
        "max_retries": int(max_retries),
        "chat_model": str(chat_model),
        "top_k": int(top_k),
        "runtime_filters": runtime_filters,
        "use_hybrid": bool(use_hybrid),
        "use_model_tiering": bool(use_model_tiering),
        "enable_live_card_api": bool(enable_live_card_api),
        "api_key": str(api_key or "").strip(),
        "tavily_api_key": str(tavily_api_key or "").strip(),
        "web_max_results": int(web_max_results),
        "ls_status": ls_status,
        "chunk_count": chunk_count,
    }
