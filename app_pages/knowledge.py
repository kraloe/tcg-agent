from __future__ import annotations

import math
from typing import Any

import pandas as pd
import streamlit as st

from src.config import Settings
from src.games import GameProfile, get_game_profile
from src.graph.workflow import get_mermaid_diagram
from src.ingestion.chunker import load_and_chunk_all
from src.ingestion.mtg_chunker import load_and_chunk_mtg_all
from src.ingestion.onepiece_chunker import load_and_chunk_onepiece_all
from src.ingestion.optcg import OPTCGClient
from src.ingestion.pokemon_chunker import load_and_chunk_pokemon_all
from src.ingestion.scryfall import ScryfallClient
from src.ingestion.tcgdex import TCGdexClient
from src.ingestion.ygoprodeck import YGOPRODeckClient
from src.retrieval.vectorstore import build_vectorstore
from src.ui.runtime import (
    clear_runtime_caches,
    format_banlist_badge,
    format_legality_badge,
    get_app_settings,
    load_catalog_data,
    sanitize_mermaid_for_streamlit,
)

CARDS_PER_PAGE = 12


def _ask_coach_from_knowledge(prompt: str) -> None:
    st.session_state.pending_chat_prompt = prompt
    st.switch_page("app_pages/chat.py")


settings: Settings = st.session_state.get("app_settings") or get_app_settings()
cfg: dict[str, Any] = st.session_state.get("runtime_cfg") or {}
game_id: str = cfg.get("game_id", "yugioh")
game_profile: GameProfile = cfg.get("game_profile") or get_game_profile(game_id)
game_raw_dir = cfg.get("game_raw_dir") or game_profile.resolve_raw_dir(settings)
game_collection = cfg.get("game_collection_name") or game_profile.resolve_collection_name(settings)

api_key: str = cfg.get("api_key", settings.openai_api_key)
chunk_count: int = cfg.get("chunk_count", 0)
custom_glossary: dict[str, str] = st.session_state.get("custom_glossary", {})

cards, rulings, catalog_stats = load_catalog_data(str(game_raw_dir), game_id=game_id)
merged_glossary = game_profile.merge_glossary(custom_glossary)

st.title(f"{game_profile.short_label} · 카드 DB 탐색 & 아키텍처", icon=":material/database:")
if game_id == "mtg":
    st.caption(
        f"완전 격리된 MTG 저장소(`{game_collection}`) · Scryfall API 수집/색인 관리 · LangGraph 상태 그래프 시각화"
    )
elif game_id == "pokemon":
    st.caption(
        f"완전 격리된 포켓몬 TCG 저장소(`{game_collection}`) · TCGdex API 수집/색인 관리 · LangGraph 상태 그래프 시각화"
    )
elif game_id == "onepiece":
    st.caption(
        f"완전 격리된 원피스 카드게임 저장소(`{game_collection}`) · OPTCG API 수집/색인 관리 · LangGraph 상태 그래프 시각화"
    )
else:
    st.caption(
        f"완전 격리된 유희왕 저장소(`{game_collection}`) · YGOPRODeck API 수집/색인 관리 · LangGraph 상태 그래프 시각화"
    )

m1, m2, m3, m4 = st.columns(4)
m1.metric("색인된 Chroma 청크", f"{chunk_count:,}개")
m2.metric("등록 카드 풀", f"{catalog_stats['total_cards']:,}장")
m3.metric("공식 룰/재정 Q&A", f"{catalog_stats['total_rulings']:,}건")
m4.metric("은어 치환 사전", f"{len(merged_glossary):,}종")

tab_explorer, tab_pipeline, tab_arch = st.tabs(
    ["카드·재정 탐색기", "데이터 수집 & 색인 관리", "LangGraph 아키텍처 & 은어 사전"],
    on_change="rerun",
)

if tab_explorer.open:
    with tab_explorer:
        with st.container(horizontal=True, vertical_alignment="bottom"):
            if game_id == "mtg":
                search_placeholder = "예: Entomb, Reanimate, 무덤"
            elif game_id == "pokemon":
                search_placeholder = "예: 리자몽 ex, 이상한 사탕, 테라스탈"
            elif game_id == "onepiece":
                search_placeholder = "예: 조로, 속공, 2000, OP01-001"
            else:
                search_placeholder = "예: 무덤의 지명자, 제외, 패에서 버리고"
            search_query = st.text_input(
                "카드명, 효과 텍스트, 공식 룰 검색",
                placeholder=search_placeholder,
                live=True,
                key=f"knowledge_search_query_{game_id}",
            )
            kind_filter = st.segmented_control(
                "문서 유형",
                options=["카드", "공식 재정"],
                default="카드",
                key=f"knowledge_kind_filter_{game_id}",
            )

        q_lower = (search_query or "").strip().lower()

        if kind_filter != "공식 재정":
            if game_id == "mtg":
                f_col1, f_col2, f_col3 = st.columns([2, 2, 2], vertical_alignment="bottom")
                modern_filter = f_col1.pills(
                    "Modern 적법성 필터",
                    options=["legal", "banned", "not_legal"],
                    selection_mode="multi",
                    key="mtg_know_modern_filter",
                )
                type_filter = f_col2.pills(
                    "카드 유형 필터",
                    options=["Creature", "Instant", "Sorcery", "Artifact", "Enchantment", "Land"],
                    selection_mode="multi",
                    key="mtg_know_type_filter",
                )
                color_filter = f_col3.pills(
                    "색 정체성 필터",
                    options=["W", "U", "B", "R", "G"],
                    selection_mode="multi",
                    key="mtg_know_color_filter",
                )

                filtered_cards = []
                for card in cards:
                    if modern_filter and str(card.get("legal_modern") or "not_legal") not in modern_filter:
                        continue
                    if type_filter:
                        ct_str = str(card.get("card_type") or "")
                        if not any(t.lower() in ct_str.lower() for t in type_filter):
                            continue
                    if color_filter:
                        ci = set(card.get("color_identity") or [])
                        if not any(c in ci for c in color_filter):
                            continue
                    if q_lower:
                        haystack = " ".join(
                            str(card.get(f) or "")
                            for f in ("name_kr", "name_en", "card_type", "mana_cost", "desc")
                        ).lower()
                        if q_lower not in haystack:
                            continue
                    filtered_cards.append(card)
            elif game_id == "pokemon":
                f_col1, f_col2, f_col3 = st.columns([2, 2, 2], vertical_alignment="bottom")
                std_filter = f_col1.pills(
                    "Standard 적법성 필터",
                    options=["legal", "not_legal"],
                    selection_mode="multi",
                    key="pkmn_know_std_filter",
                )
                super_filter = f_col2.pills(
                    "카드 구분 필터",
                    options=["Pokémon", "Trainer", "Energy"],
                    selection_mode="multi",
                    key="pkmn_know_super_filter",
                )
                reg_filter = f_col3.pills(
                    "레귤레이션 마크",
                    options=["G", "H", "I"],
                    selection_mode="multi",
                    key="pkmn_know_reg_filter",
                )

                filtered_cards = []
                for card in cards:
                    if std_filter and str(card.get("legal_standard") or "not_legal") not in std_filter:
                        continue
                    if super_filter and str(card.get("supertype") or "") not in super_filter:
                        continue
                    if reg_filter and str(card.get("regulation_mark") or "").upper() not in reg_filter:
                        continue
                    if q_lower:
                        haystack = " ".join(
                            str(card.get(f) or "")
                            for f in ("name_kr", "name_en", "supertype", "regulation_mark", "desc")
                        ).lower()
                        if q_lower not in haystack:
                            continue
                    filtered_cards.append(card)
            elif game_id == "onepiece":
                f_col1, f_col2, f_col3 = st.columns([2, 2, 2], vertical_alignment="bottom")
                op_type_filter = f_col1.pills(
                    "카드 유형 필터",
                    options=["Leader", "Character", "Event", "Stage"],
                    selection_mode="multi",
                    key="op_know_type_filter",
                )
                op_color_filter = f_col2.pills(
                    "색상 필터",
                    options=["Red", "Black", "Purple", "Blue", "Yellow", "Green"],
                    selection_mode="multi",
                    key="op_know_color_filter",
                )
                op_counter_filter = f_col3.pills(
                    "카운터 필터",
                    options=[2000, 1000, 0],
                    format_func=lambda c: f"+{c}" if c > 0 else "0 (브릭)",
                    selection_mode="multi",
                    key="op_know_counter_filter",
                )

                filtered_cards = []
                for card in cards:
                    if op_type_filter and str(card.get("card_type") or "") not in op_type_filter:
                        continue
                    if op_color_filter:
                        cols = set(card.get("colors") or [])
                        if not any(c in cols for c in op_color_filter):
                            continue
                    if op_counter_filter and int(card.get("counter") or 0) not in op_counter_filter:
                        continue
                    if q_lower:
                        haystack = " ".join(
                            str(card.get(f) or "")
                            for f in ("card_id", "name_kr", "name_en", "card_type", "traits", "desc")
                        ).lower()
                        if q_lower not in haystack:
                            continue
                    filtered_cards.append(card)
            else:
                f_col1, f_col2, f_col3 = st.columns([2, 2, 2], vertical_alignment="bottom")
                ban_filter = f_col1.pills(
                    "OCG 금제 필터",
                    options=["Forbidden", "Limited", "Semi-Limited", "Unlimited"],
                    selection_mode="multi",
                    key="knowledge_ban_filter",
                )
                type_filter = f_col2.pills(
                    "카드 유형 필터",
                    options=["Monster", "Spell", "Trap"],
                    selection_mode="multi",
                    key="knowledge_type_filter",
                )
                archetypes = sorted(
                    {str(c.get("archetype") or "").strip() for c in cards if str(c.get("archetype") or "").strip()}
                )
                arch_filter = f_col3.selectbox(
                    "아키타입 필터",
                    options=["전체", *archetypes],
                    key="knowledge_arch_filter",
                )

                filtered_cards = []
                for card in cards:
                    if ban_filter and str(card.get("ban_ocg") or "Unlimited") not in ban_filter:
                        continue
                    if type_filter:
                        ct_str = str(card.get("card_type") or "")
                        if not any(t.lower() in ct_str.lower() for t in type_filter):
                            continue
                    if arch_filter and arch_filter != "전체":
                        if str(card.get("archetype") or "").strip() != arch_filter:
                            continue
                    if q_lower:
                        haystack = " ".join(
                            str(card.get(f) or "")
                            for f in ("name_kr", "name_en", "card_type", "archetype", "desc")
                        ).lower()
                        if q_lower not in haystack:
                            continue
                    filtered_cards.append(card)

            page_key = f"knowledge_card_page_{game_id}"
            total_pages = max(1, math.ceil(len(filtered_cards) / CARDS_PER_PAGE))
            cur_page = int(st.session_state.get(page_key, 1))
            cur_page = max(1, min(cur_page, total_pages))
            st.session_state[page_key] = cur_page

            nav_c1, nav_c2, nav_c3 = st.columns([3, 1, 1], vertical_alignment="center")
            nav_c1.caption(f"검색 결과: `{len(filtered_cards)}`장 (페이지 `{cur_page} / {total_pages}`)")
            if nav_c2.button("이전 페이지", disabled=(cur_page <= 1), width="stretch", key=f"know_prev_page_{game_id}"):
                st.session_state[page_key] = cur_page - 1
                st.rerun()
            if nav_c3.button("다음 페이지", disabled=(cur_page >= total_pages), width="stretch", key=f"know_next_page_{game_id}"):
                st.session_state[page_key] = cur_page + 1
                st.rerun()

            start_idx = (cur_page - 1) * CARDS_PER_PAGE
            page_cards = filtered_cards[start_idx : start_idx + CARDS_PER_PAGE]
            for idx, card in enumerate(page_cards, start=start_idx):
                title_kr = card.get("name_kr") or card.get("name_en") or "Unknown"
                title_en = card.get("name_en") or ""
                with st.container(border=True, key=f"card_box_{game_id}_{idx}_{title_en or title_kr}"):
                    img_url = str(card.get("image_url") or "").strip()
                    if img_url:
                        col_img, col_body = st.columns([1, 5], vertical_alignment="top")
                        with col_img:
                            st.image(img_url, alt=f"{title_kr} 카드 일러스트", width="stretch")
                    else:
                        col_body = st.container()

                    with col_body:
                        en_suffix = f" ({title_en})" if title_en and title_en != title_kr else ""
                        head_col, btn_col = st.columns([4, 1], vertical_alignment="center")
                        with head_col:
                            st.markdown(f"**{title_kr}{en_suffix}**")
                            if game_id == "mtg":
                                mod_badge = format_legality_badge(str(card.get("legal_modern") or "not_legal"))
                                cmd_badge = format_legality_badge(str(card.get("legal_commander") or "not_legal"))
                                mana_str = f"`{card.get('mana_cost')}` · " if card.get("mana_cost") else ""
                                st.markdown(
                                    f"{mana_str}`:blue[{card.get('card_type', '')}]` · "
                                    f"Modern {mod_badge} · EDH {cmd_badge}"
                                )
                            elif game_id == "pokemon":
                                std_badge = format_legality_badge(str(card.get("legal_standard") or "not_legal"))
                                sub_str = ", ".join(card.get("subtypes") or [])
                                hp_val = int(card.get("hp") or 0)
                                hp_str = f"`HP {hp_val}` · " if hp_val > 0 else ""
                                reg_str = f"`Reg {card.get('regulation_mark')}` · " if card.get("regulation_mark") else ""
                                st.markdown(
                                    f"{hp_str}{reg_str}`:blue[{card.get('supertype', '')} ({sub_str or '일반'})]` · "
                                    f"Standard {std_badge}"
                                )
                            elif game_id == "onepiece":
                                ban_badge = format_banlist_badge(str(card.get("ban_status") or "Unlimited"))
                                col_str = "/".join(card.get("colors") or []) or "-"
                                cid_str = card.get("card_id") or "-"
                                cnt_val = int(card.get("counter") or 0)
                                st.markdown(
                                    f"`{cid_str}` · `:blue[{card.get('card_type', '')} · {col_str}]` · "
                                    f"`Cost {card.get('cost', 0)} / Power {card.get('power', 0)} / +{cnt_val}` · {ban_badge}"
                                )
                            else:
                                ocg_badge = format_banlist_badge(str(card.get("ban_ocg") or "Unlimited"))
                                tcg_badge = format_banlist_badge(str(card.get("ban_tcg") or "Unlimited"))
                                st.markdown(
                                    f"`:blue[{card.get('card_type', '')}]` · "
                                    f"OCG {ocg_badge} · TCG {tcg_badge}"
                                )
                        with btn_col:
                            if st.button(
                                "AI에게 질문",
                                icon=":material/chat:",
                                type="secondary",
                                width="stretch",
                                key=f"ask_card_{game_id}_{idx}_{title_en or title_kr}",
                            ):
                                _ask_coach_from_knowledge(
                                    f"'{title_kr}'({title_en}) 카드의 실전 시너지, 투입 가치, 그리고 공식 룰 주의점을 알려줘"
                                )
                        st.write(card.get("desc", ""))
                        parts = card.get("effect_parts") or {}
                        if isinstance(parts, dict) and any(parts.values()):
                            if game_id == "mtg":
                                expander_label = "오라클 능력 청킹 분할 보기"
                                role_pairs = (("cost", "발동·활성화 비용"), ("trigger", "유발 조건"), ("effect", "오라클 효과"))
                            elif game_id == "pokemon":
                                expander_label = "포켓몬 특성·기술 청킹 분할 보기"
                                role_pairs = (("ability", "특성"), ("attack", "기술"), ("effect", "카드 효과/규칙"))
                            elif game_id == "onepiece":
                                expander_label = "원피스 효과 의미 청킹 분할 보기"
                                role_pairs = (("condition", "발동 조건"), ("cost", "코스트"), ("effect", "카드 효과"))
                            else:
                                expander_label = "PSCT 의미 청킹 분할 보기"
                                role_pairs = (("condition", "발동 조건"), ("cost", "코스트/대상"), ("effect", "효과 처리"))
                            with st.expander(expander_label):
                                for role_key, label in role_pairs:
                                    if parts.get(role_key):
                                        st.markdown(f"- **{label}:** {parts[role_key]}")
        else:
            filtered_rulings = []
            for ruling in rulings:
                if q_lower:
                    haystack = " ".join(
                        [
                            str(ruling.get("title") or ""),
                            str(ruling.get("question") or ""),
                            str(ruling.get("answer") or ""),
                            " ".join(ruling.get("related_cards") or []),
                        ]
                    ).lower()
                    if q_lower not in haystack:
                        continue
                filtered_rulings.append(ruling)

            st.caption(f"공식 룰/재정 검색 결과: `{len(filtered_rulings)}`건")
            for idx, ruling in enumerate(filtered_rulings):
                with st.container(border=True, key=f"ruling_box_{game_id}_{idx}"):
                    r_head, r_btn = st.columns([4, 1], vertical_alignment="center")
                    with r_head:
                        st.markdown(
                            f"**{ruling.get('title', '공식 재정')}** · "
                            f":gray-badge[{ruling.get('source', '공식 재정')}]"
                        )
                        if ruling.get("related_cards"):
                            st.caption("관련 카드: " + ", ".join(ruling["related_cards"]))
                    with r_btn:
                        if st.button(
                            "AI에게 질문",
                            icon=":material/chat:",
                            type="secondary",
                            width="stretch",
                            key=f"ask_ruling_{game_id}_{idx}",
                        ):
                            _ask_coach_from_knowledge(
                                f"'{ruling.get('title', '공식 재정')}' 룰과 관련해 실전에서 적용되는 구체적인 예시를 알려줘"
                            )
                    st.markdown(f"**Q.** {ruling.get('question', '')}")
                    st.markdown(f"**A.** {ruling.get('answer', '')}")

if tab_pipeline.open:
    with tab_pipeline:
        if settings.byok_only:
            st.info(
                "공개 BYOK 모드에서는 공유 서버 디스크 보호를 위해 데이터 파일 덮어쓰기 및 벡터 인덱스 재구축 버튼이 비활성화됩니다. "
                "내장 한국어/영문 BM25 하이브리드 검색과 실시간 카드 API 보강 조회는 그대로 동작합니다.",
                title="공개 모드 읽기 전용 안내",
                icon=":material/lock:",
            )
        if game_id == "mtg":
            st.subheader("Scryfall API 수집 및 MTG ChromaDB 재색인", icon=":material/refresh:")
            st.caption(
                f"한국어 MTG 시드 카드·룰과 Scryfall API 카드를 영문명 기준으로 병합한 뒤 격리 컬렉션(`{game_collection}`)에 색인합니다."
            )
            col_fetch, col_index = st.columns(2)
            with col_fetch:
                with st.container(border=True):
                    st.markdown("**1단계. Scryfall MTG 카드 수집**")
                    fetch_mode = st.segmented_control(
                        "수집 방식",
                        options=["인기 스테이플(EDHREC)", "Scryfall 쿼리 검색", "카드명(영문) 검색"],
                        default="인기 스테이플(EDHREC)",
                        key="mtg_fetch_mode",
                        width="stretch",
                    )
                    fetch_keyword = ""
                    if fetch_mode == "Scryfall 쿼리 검색":
                        fetch_keyword = st.text_input(
                            "Scryfall 검색 쿼리",
                            placeholder="예: f:modern t:instant cmc<=2",
                            key="mtg_fetch_query",
                        )
                    elif fetch_mode == "카드명(영문) 검색":
                        fetch_keyword = st.text_input(
                            "영문 카드명 키워드",
                            placeholder="예: Sheoldred, Ragavan, Urza's Saga",
                            key="mtg_fetch_name",
                        )

                    fetch_limit = st.number_input(
                        "최대 수집 카드 수",
                        min_value=5,
                        max_value=200,
                        value=30,
                        step=5,
                        key="mtg_fetch_limit",
                    )
                    merge_existing = st.checkbox(
                        "기존 수집 카드에 병합 저장 (중복 자동 제거)",
                        value=True,
                        key="mtg_merge_existing",
                    )
                    if st.button("Scryfall 카드 수집 실행", icon=":material/download:", width="stretch", key="mtg_fetch_btn", disabled=settings.byok_only):
                        if fetch_mode != "인기 스테이플(EDHREC)" and not fetch_keyword.strip():
                            st.warning("Scryfall 쿼리 또는 영문 카드명을 입력해 주세요.")
                        else:
                            with st.spinner("Scryfall API에서 카드 데이터를 가져오는 중..."):
                                try:
                                    client = ScryfallClient()
                                    if fetch_mode == "인기 스테이플(EDHREC)":
                                        query_str = "f:modern OR f:commander"
                                    elif fetch_mode == "Scryfall 쿼리 검색":
                                        query_str = fetch_keyword.strip()
                                    else:
                                        query_str = f'name:"{fetch_keyword.strip()}"'
                                    fetched = client.fetch_cards(
                                        query=query_str,
                                        order="edhrec",
                                        limit=int(fetch_limit),
                                    )
                                    out_path = game_raw_dir / "scryfall_cards.json"
                                    if merge_existing:
                                        _, added_cnt, total_cnt = client.merge_and_save_cards(fetched, out_path)
                                        msg = f"수집 {len(fetched)}장 중 신규 {added_cnt}장을 병합해 총 {total_cnt}장을 저장했습니다."
                                    else:
                                        client.save_cards(fetched, out_path)
                                        msg = f"카드 {len(fetched)}장을 저장했습니다: {out_path.name}"
                                    clear_runtime_caches()
                                    st.success(msg)
                                    st.rerun()
                                except Exception as exc:
                                    st.error(f"Scryfall 수집 실패: {exc}", title="수집 실패")

            with col_index:
                with st.container(border=True):
                    st.markdown("**2단계. MTG ChromaDB 벡터 인덱스 구축 / 갱신**")
                    st.caption(
                        f"임베딩 모델: `{settings.embedding_model}` · 격리 컬렉션: `{game_collection}`"
                    )
                    if st.button("MTG 벡터 DB 인덱스 재구축", icon=":material/database:", type="primary", width="stretch", key="mtg_rebuild_btn", disabled=settings.byok_only):
                        if not api_key:
                            st.error("벡터 임베딩 생성을 위해 사이드바에 OpenAI API Key를 입력해 주세요.")
                        else:
                            with st.spinner("MTG 오라클 의미 청킹 및 ChromaDB 색인 중..."):
                                try:
                                    docs, stats = load_and_chunk_mtg_all(game_raw_dir)
                                    build_vectorstore(
                                        documents=docs,
                                        persist_dir=settings.chroma_persist_dir,
                                        api_key=api_key,
                                        embedding_model=settings.embedding_model,
                                        collection_name=game_collection,
                                        reset=True,
                                    )
                                    clear_runtime_caches()
                                    st.success(
                                        f"MTG 색인 완료! 총 {stats['total_chunks']}청크 "
                                        f"(시드 {stats['seed_cards']} + API {stats['api_cards_added']}장, "
                                        f"룰 {stats['total_rulings']}건)"
                                    )
                                    st.rerun()
                                except Exception as exc:
                                    st.error(f"MTG 인덱스 구축 실패: {exc}", title="색인 실패")
        elif game_id == "pokemon":
            st.subheader("TCGdex API 수집 및 포켓몬 ChromaDB 재색인", icon=":material/refresh:")
            st.caption(
                f"한국어 포켓몬 시드 카드·룰과 TCGdex v2 API 카드를 병합한 뒤 격리 컬렉션(`{game_collection}`)에 색인합니다."
            )
            col_fetch, col_index = st.columns(2)
            with col_fetch:
                with st.container(border=True):
                    st.markdown("**1단계. TCGdex 포켓몬 카드 수집**")
                    pkmn_lang = st.segmented_control(
                        "검색 언어",
                        options=["en", "ko"],
                        format_func=lambda x: "영문(EN)" if x == "en" else "한국어(KO)",
                        default="en",
                        key="pkmn_fetch_lang",
                        width="stretch",
                    )
                    fetch_keyword = st.text_input(
                        "카드명 키워드",
                        value="Charizard",
                        placeholder="예: Charizard, Dragapult, 리자몽",
                        key="pkmn_fetch_name",
                    )
                    fetch_limit = st.number_input(
                        "최대 수집 카드 수",
                        min_value=5,
                        max_value=100,
                        value=20,
                        step=5,
                        key="pkmn_fetch_limit",
                    )
                    merge_existing = st.checkbox(
                        "기존 수집 카드에 병합 저장 (중복 자동 제거)",
                        value=True,
                        key="pkmn_merge_existing",
                    )
                    if st.button("TCGdex 카드 수집 실행", icon=":material/download:", width="stretch", key="pkmn_fetch_btn", disabled=settings.byok_only):
                        if not fetch_keyword.strip():
                            st.warning("검색할 카드명 키워드를 입력해 주세요.")
                        else:
                            with st.spinner("TCGdex API에서 포켓몬 카드 데이터를 가져오는 중..."):
                                try:
                                    client = TCGdexClient()
                                    fetched = client.fetch_cards(
                                        query=fetch_keyword.strip(),
                                        lang=pkmn_lang or "en",
                                        limit=int(fetch_limit),
                                    )
                                    out_path = game_raw_dir / "tcgdex_cards.json"
                                    if merge_existing:
                                        _, added_cnt, total_cnt = client.merge_and_save_cards(fetched, out_path)
                                        msg = f"수집 {len(fetched)}장 중 신규 {added_cnt}장을 병합해 총 {total_cnt}장을 저장했습니다."
                                    else:
                                        client.save_cards(fetched, out_path)
                                        msg = f"카드 {len(fetched)}장을 저장했습니다: {out_path.name}"
                                    clear_runtime_caches()
                                    st.success(msg)
                                    st.rerun()
                                except Exception as exc:
                                    st.error(f"TCGdex 수집 실패: {exc}", title="수집 실패")

            with col_index:
                with st.container(border=True):
                    st.markdown("**2단계. 포켓몬 ChromaDB 벡터 인덱스 구축 / 갱신**")
                    st.caption(
                        f"임베딩 모델: `{settings.embedding_model}` · 격리 컬렉션: `{game_collection}`"
                    )
                    if st.button("포켓몬 벡터 DB 인덱스 재구축", icon=":material/database:", type="primary", width="stretch", key="pkmn_rebuild_btn", disabled=settings.byok_only):
                        if not api_key:
                            st.error("벡터 임베딩 생성을 위해 사이드바에 OpenAI API Key를 입력해 주세요.")
                        else:
                            with st.spinner("포켓몬 카드 의미 청킹 및 ChromaDB 색인 중..."):
                                try:
                                    docs, stats = load_and_chunk_pokemon_all(game_raw_dir)
                                    build_vectorstore(
                                        documents=docs,
                                        persist_dir=settings.chroma_persist_dir,
                                        api_key=api_key,
                                        embedding_model=settings.embedding_model,
                                        collection_name=game_collection,
                                        reset=True,
                                    )
                                    clear_runtime_caches()
                                    st.success(
                                        f"포켓몬 색인 완료! 총 {stats['total_chunks']}청크 "
                                        f"(시드 {stats['seed_cards']} + API {stats['api_cards_added']}장, "
                                        f"룰 {stats['total_rulings']}건)"
                                    )
                                    st.rerun()
                                except Exception as exc:
                                    st.error(f"포켓몬 인덱스 구축 실패: {exc}", title="색인 실패")
        elif game_id == "onepiece":
            st.subheader("OPTCG API 수집 및 원피스 ChromaDB 재색인", icon=":material/refresh:")
            st.caption(
                f"한국어 원피스 시드 카드·룰과 OPTCG API 카드를 병합한 뒤 격리 컬렉션(`{game_collection}`)에 색인합니다."
            )
            col_fetch, col_index = st.columns(2)
            with col_fetch:
                with st.container(border=True):
                    st.markdown("**1단계. OPTCG API 카드 수집**")
                    op_fetch_mode = st.segmented_control(
                        "수집 방식",
                        options=["키워드/색상 필터", "카드번호(ID) 조회"],
                        default="키워드/색상 필터",
                        key="op_fetch_mode",
                        width="stretch",
                    )
                    op_kw = st.text_input(
                        "검색어 또는 카드번호",
                        value="Zoro" if op_fetch_mode != "카드번호(ID) 조회" else "OP01-001",
                        placeholder="예: Zoro, Red, Straw Hat 또는 OP01-025",
                        key="op_fetch_kw",
                    )
                    op_limit = st.number_input(
                        "최대 수집 카드 수",
                        min_value=5,
                        max_value=100,
                        value=25,
                        step=5,
                        key="op_fetch_limit",
                    )
                    op_merge = st.checkbox(
                        "기존 수집 카드에 병합 저장 (중복 자동 제거)",
                        value=True,
                        key="op_merge_existing",
                    )
                    if st.button("OPTCG 카드 수집 실행", icon=":material/download:", width="stretch", key="op_fetch_btn", disabled=settings.byok_only):
                        if not op_kw.strip():
                            st.warning("검색어 또는 카드번호를 입력해 주세요.")
                        else:
                            with st.spinner("OPTCG API에서 원피스 카드 데이터를 가져오는 중..."):
                                try:
                                    client = OPTCGClient()
                                    fetched = client.fetch_cards(
                                        query="" if op_fetch_mode == "카드번호(ID) 조회" else op_kw.strip(),
                                        card_id=op_kw.strip() if op_fetch_mode == "카드번호(ID) 조회" else None,
                                        limit=int(op_limit),
                                    )
                                    out_path = game_raw_dir / "optcg_cards.json"
                                    if op_merge:
                                        _, added_cnt, total_cnt = client.merge_and_save_cards(fetched, out_path)
                                        msg = f"수집 {len(fetched)}장 중 신규 {added_cnt}장을 병합해 총 {total_cnt}장을 저장했습니다."
                                    else:
                                        client.save_cards(fetched, out_path)
                                        msg = f"카드 {len(fetched)}장을 저장했습니다: {out_path.name}"
                                    clear_runtime_caches()
                                    st.success(msg)
                                    st.rerun()
                                except Exception as exc:
                                    st.error(f"OPTCG 수집 실패: {exc}", title="수집 실패")

            with col_index:
                with st.container(border=True):
                    st.markdown("**2단계. 원피스 ChromaDB 벡터 인덱스 구축 / 갱신**")
                    st.caption(
                        f"임베딩 모델: `{settings.embedding_model}` · 격리 컬렉션: `{game_collection}`"
                    )
                    if st.button("원피스 벡터 DB 인덱스 재구축", icon=":material/database:", type="primary", width="stretch", key="op_rebuild_btn", disabled=settings.byok_only):
                        if not api_key:
                            st.error("벡터 임베딩 생성을 위해 사이드바에 OpenAI API Key를 입력해 주세요.")
                        else:
                            with st.spinner("원피스 카드 의미 청킹 및 ChromaDB 색인 중..."):
                                try:
                                    docs, stats = load_and_chunk_onepiece_all(game_raw_dir)
                                    build_vectorstore(
                                        documents=docs,
                                        persist_dir=settings.chroma_persist_dir,
                                        api_key=api_key,
                                        embedding_model=settings.embedding_model,
                                        collection_name=game_collection,
                                        reset=True,
                                    )
                                    clear_runtime_caches()
                                    st.success(
                                        f"원피스 색인 완료! 총 {stats['total_chunks']}청크 "
                                        f"(시드 {stats['seed_cards']} + API {stats['api_cards_added']}장, "
                                        f"룰 {stats['total_rulings']}건)"
                                    )
                                    st.rerun()
                                except Exception as exc:
                                    st.error(f"원피스 인덱스 구축 실패: {exc}", title="색인 실패")
        else:
            st.subheader("YGOPRODeck API 수집 및 ChromaDB 재색인", icon=":material/refresh:")
            st.caption(
                f"한국어 핵심 시드 카드 및 공식 재정과 YGOPRODeck API v7 카드를 병합해 격리 컬렉션(`{game_collection}`)에 색인합니다."
            )

            col_fetch, col_index = st.columns(2)
            with col_fetch:
                with st.container(border=True):
                    st.markdown("**1단계. YGOPRODeck 카드 수집**")
                    fetch_mode = st.segmented_control(
                        "수집 방식",
                        options=["스테이플", "아키타입 검색", "카드명(영문) 검색"],
                        default="스테이플",
                        key="ygo_fetch_mode",
                        width="stretch",
                    )
                    fetch_keyword = ""
                    if fetch_mode == "아키타입 검색":
                        fetch_keyword = st.text_input(
                            "영문 아키타입명",
                            placeholder="예: Snake-Eye, Blue-Eyes, Fiendsmith, Branded",
                            key="ygo_fetch_archetype",
                        )
                    elif fetch_mode == "카드명(영문) 검색":
                        fetch_keyword = st.text_input(
                            "영문 카드명 키워드",
                            placeholder="예: Ash Blossom, Bystial, Mulcharmy",
                            key="ygo_fetch_fname",
                        )

                    fetch_limit = st.number_input(
                        "최대 수집 카드 수",
                        min_value=5,
                        max_value=200,
                        value=30,
                        step=5,
                        key="ygo_fetch_limit",
                    )
                    merge_existing = st.checkbox(
                        "기존 수집 카드에 병합 저장 (중복 자동 제거)",
                        value=True,
                        key="ygo_merge_existing",
                    )
                    if st.button("YGOPRODeck 카드 수집 실행", icon=":material/download:", width="stretch", key="ygo_fetch_btn", disabled=settings.byok_only):
                        if fetch_mode != "스테이플" and not fetch_keyword.strip():
                            st.warning("검색할 아키타입명 또는 영문 카드명을 입력해 주세요.")
                        else:
                            with st.spinner("YGOPRODeck API v7에서 카드 데이터를 가져오는 중..."):
                                try:
                                    client = YGOPRODeckClient()
                                    fetched = client.fetch_cards(
                                        staple=(fetch_mode == "스테이플"),
                                        archetype=fetch_keyword.strip() if fetch_mode == "아키타입 검색" else None,
                                        fname=fetch_keyword.strip() if fetch_mode == "카드명(영문) 검색" else None,
                                        limit=int(fetch_limit),
                                    )
                                    out_path = game_raw_dir / "ygoprodeck_cards.json"
                                    if merge_existing:
                                        _, added_cnt, total_cnt = client.merge_and_save_cards(fetched, out_path)
                                        msg = f"수집 {len(fetched)}장 중 신규 {added_cnt}장을 병합해 총 {total_cnt}장을 저장했습니다."
                                    else:
                                        client.save_cards(fetched, out_path)
                                        msg = f"카드 {len(fetched)}장을 저장했습니다: {out_path.name}"
                                    clear_runtime_caches()
                                    st.success(msg)
                                    st.rerun()
                                except Exception as exc:
                                    st.error(f"YGOPRODeck 수집 실패: {exc}", title="수집 실패")

            with col_index:
                with st.container(border=True):
                    st.markdown("**2단계. ChromaDB 벡터 인덱스 구축 / 갱신**")
                    st.caption(
                        f"임베딩 모델: `{settings.embedding_model}` · 격리 컬렉션: `{game_collection}`"
                    )
                    if st.button("벡터 DB 인덱스 재구축", icon=":material/database:", type="primary", width="stretch", key="ygo_rebuild_btn", disabled=settings.byok_only):
                        if not api_key:
                            st.error("벡터 임베딩 생성을 위해 사이드바에 OpenAI API Key를 입력해 주세요.")
                        else:
                            with st.spinner("PSCT 의미 청킹 및 ChromaDB 색인 중..."):
                                try:
                                    docs, stats = load_and_chunk_all(game_raw_dir)
                                    build_vectorstore(
                                        documents=docs,
                                        persist_dir=settings.chroma_persist_dir,
                                        api_key=api_key,
                                        embedding_model=settings.embedding_model,
                                        collection_name=game_collection,
                                        reset=True,
                                    )
                                    clear_runtime_caches()
                                    st.success(
                                        f"색인 완료! 총 {stats['total_chunks']}청크 "
                                        f"(시드 {stats['seed_cards']} + API {stats['api_cards_added']}장, "
                                        f"재정 {stats['total_rulings']}건)"
                                    )
                                    st.rerun()
                                except Exception as exc:
                                    st.error(f"인덱스 구축 실패: {exc}", title="색인 실패")

if tab_arch.open:
    with tab_arch:
        st.subheader("LangGraph 상태 그래프 다이어그램", icon=":material/account_tree:")
        diagram_stage = st.segmented_control(
            "확인할 그래프 Stage 선택",
            options=[1, 2, 3],
            default=3,
            format_func=lambda s: f"Stage {s}",
            key="arch_diagram_stage",
        )
        chosen_stage = int(diagram_stage or 3)
        mermaid_src = sanitize_mermaid_for_streamlit(get_mermaid_diagram(stage=chosen_stage))
        st.mermaid_chart(
            mermaid_src,
            alt=f"LangGraph Stage {chosen_stage} 에이전트 노드 및 조건부 분기 흐름도",
        )

        st.subheader(
            f"{game_profile.short_label} 은어 → 공식 용어 치환 사전 & 실시간 테스트",
            icon=":material/menu_book:",
        )
        g_col1, g_col2 = st.columns([3, 2], vertical_alignment="top")
        with g_col1:
            glossary_df = pd.DataFrame(
                [{"은어/줄임말": k, "공식 카드 텍스트 매핑": v} for k, v in merged_glossary.items()]
            )
            st.dataframe(
                glossary_df,
                width="stretch",
                hide_index=True,
                alt=f"{game_profile.short_label} 플레이어 은어를 공식 카드 텍스트 용어로 매핑하는 사전 항목 테이블",
            )
        with g_col2:
            with st.container(border=True):
                st.markdown("**질의 은어·한영 카드명 치환 미리보기**")
                if game_id == "mtg":
                    preview_placeholder = "예: 램프랑 리애니 번개 카운터"
                elif game_id == "pokemon":
                    preview_placeholder = "예: 사탕 진화랑 보스 프라이즈 리자몽 ex"
                elif game_id == "onepiece":
                    preview_placeholder = "예: 속공 2000카운터 롤로노아 조로 오타마"
                else:
                    preview_placeholder = "예: 우라라랑 무덤의 지명자 패트랩 케어"
                preview_query = st.text_input(
                    "테스트 질의 입력",
                    placeholder=preview_placeholder,
                    live=True,
                    key=f"glossary_preview_input_{game_id}",
                )
                matched_pairs = game_profile.preview_glossary_expansion(preview_query, custom_glossary)
                if matched_pairs:
                    for term, expansion in matched_pairs:
                        st.markdown(f"- `{term}` → **{expansion}**")
                elif preview_query.strip():
                    st.caption("사전과 직접 일치하는 은어/카드 별칭이 없습니다.")

            with st.form(f"custom_glossary_form_{game_id}"):
                st.markdown(f"**사용자 정의 {game_profile.short_label} 은어 추가 (세션 Rewriter 반영)**")
                if game_id == "mtg":
                    slang_ph = "예: 보드와이프, 리애니"
                    off_ph = "예: Wrath of God Destroy all creatures"
                elif game_id == "pokemon":
                    slang_ph = "예: 포핀, 지령"
                    off_ph = "예: 단짝 포핀 기본 포켓몬 HP 70 이하 2장"
                elif game_id == "onepiece":
                    slang_ph = "예: 갓 에넬, 아라키"
                    off_ph = "예: OP05-098 Enel 라이프 0 효과"
                else:
                    slang_ph = "예: 칙명, 어트랙터"
                    off_ph = "예: 패의 이 카드를 묘지로 보내고 발동하는 디멘션 어트랙터"
                new_slang = st.text_input("새 은어/줄임말", placeholder=slang_ph)
                new_official = st.text_input("공식 카드 텍스트/카드명 매핑", placeholder=off_ph)
                if st.form_submit_button("은어 사전에 추가", icon=":material/add:", width="stretch"):
                    if new_slang.strip() and new_official.strip():
                        by_game = dict(st.session_state.get("custom_glossary_by_game", {}))
                        cur_map = dict(by_game.get(game_id, {}))
                        cur_map[new_slang.strip()] = new_official.strip()
                        by_game[game_id] = cur_map
                        st.session_state.custom_glossary_by_game = by_game
                        st.session_state.custom_glossary = cur_map
                        st.success(f"`{new_slang.strip()}` 항목을 {game_profile.short_label} Rewriter 사전에 반영했습니다.")
                        st.rerun()
                    else:
                        st.warning("은어와 공식 매핑 내용을 모두 입력해 주세요.")
