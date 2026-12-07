from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from src.config import Settings
from src.domain.chain import (
    CHAIN_PRESETS,
    ChainLink,
    build_chain_ruling_prompt,
    infer_spell_speed,
    simulate_chain,
)
from src.domain.deck import (
    SAMPLE_OCG_DECK_TEXT,
    analyze_deck,
    build_deck_coach_prompt,
    compute_opening_hand_metrics,
)
from src.domain.mtg_deck import (
    SAMPLE_MTG_DECKS,
    analyze_mtg_deck,
    build_mtg_deck_coach_prompt,
    compute_mtg_opening_hand_metrics,
)
from src.domain.mtg_stack import (
    MTG_STACK_PRESETS,
    StackItem,
    build_mtg_stack_ruling_prompt,
    infer_mtg_speed,
    simulate_mtg_stack,
)
from src.domain.onepiece_battle import (
    ONEPIECE_BATTLE_PRESETS,
    build_onepiece_battle_ruling_prompt,
    get_don_turn_schedule,
    simulate_onepiece_battle,
)
from src.domain.onepiece_deck import (
    SAMPLE_ONEPIECE_DECKS,
    analyze_onepiece_deck,
    build_onepiece_deck_coach_prompt,
    compute_onepiece_opening_hand_metrics,
)
from src.domain.pokemon_deck import (
    SAMPLE_POKEMON_DECKS,
    analyze_pokemon_deck,
    build_pokemon_deck_coach_prompt,
    compute_pokemon_hand_and_prize_metrics,
)
from src.domain.pokemon_turn import (
    POKEMON_TURN_PRESETS,
    TurnAction,
    build_pokemon_turn_ruling_prompt,
    calculate_pokemon_damage,
    simulate_pokemon_turn,
)
from src.games import GameProfile, get_game_profile
from src.ingestion.ygoprodeck import YGOPRODeckClient
from src.ui.runtime import (
    clear_runtime_caches,
    get_app_settings,
    load_catalog_data,
    sanitize_mermaid_for_streamlit,
)

settings: Settings = st.session_state.get("app_settings") or get_app_settings()
cfg: dict[str, Any] = st.session_state.get("runtime_cfg") or {}
game_id: str = cfg.get("game_id", "yugioh")
game_profile: GameProfile = cfg.get("game_profile") or get_game_profile(game_id)
game_raw_dir = cfg.get("game_raw_dir") or game_profile.resolve_raw_dir(settings)
catalog_cards, _, _ = load_catalog_data(str(game_raw_dir), game_id=game_id)


def _render_yugioh_tools() -> None:
    if "deck_text_input" not in st.session_state:
        st.session_state.deck_text_input = SAMPLE_OCG_DECK_TEXT
    if "chain_links_state" not in st.session_state:
        st.session_state.chain_links_state = [
            dict(item) for item in CHAIN_PRESETS["증식의 G → 하루 우라라 → 무덤의 지명자"]
        ]

    st.title("유희왕 · 덱 리스트 분석 & 체인 스택 시뮬레이터", icon=":material/construction:")
    st.caption("유희왕 .ydk/텍스트 덱 금제 검사, 초기하분포 초동 확률 계산, 스펠 스피드 기반 체인 역순 처리 시뮬레이터")

    tab_deck, tab_chain = st.tabs(
        ["덱 분석 & 초동 확률 계산기", "체인 스택 시뮬레이터"],
        on_change="rerun",
    )

    if tab_deck.open:
        with tab_deck:
            with st.container(border=True):
                top_c1, top_c2, top_c3 = st.columns([2, 1, 1], vertical_alignment="bottom")
                uploaded_ydk = top_c1.file_uploader(
                    "YDK 덱 파일 업로드 (.ydk)",
                    type=["ydk"],
                    key="deck_ydk_uploader",
                )
                ban_format = top_c2.segmented_control(
                    "금제 기준",
                    options=["OCG", "TCG"],
                    default="OCG",
                    key="deck_ban_format",
                    width="stretch",
                )
                if top_c3.button("샘플 40장 덱 불러오기", icon=":material/restart_alt:", width="stretch", key="ygo_sample_btn"):
                    st.session_state.deck_text_input = SAMPLE_OCG_DECK_TEXT
                    st.rerun()

                if uploaded_ydk is not None:
                    ydk_signature = f"{uploaded_ydk.name}_{uploaded_ydk.size}"
                    if st.session_state.get("last_ydk_sig") != ydk_signature:
                        st.session_state.last_ydk_sig = ydk_signature
                        st.session_state.deck_text_input = uploaded_ydk.getvalue().decode("utf-8", errors="ignore")

                deck_raw = st.text_area(
                    "덱 리스트 입력 (.ydk 코드 또는 '3x 카드명' 형식)",
                    height=170,
                    key="deck_text_input",
                )

            active_format = "TCG" if ban_format == "TCG" else "OCG"
            analysis = analyze_deck(deck_raw, catalog_cards, banlist_format=active_format)

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("메인 덱 매수", f"{analysis.main_count}장")
            m2.metric("엑스트라 / 사이드", f"{analysis.extra_count} / {analysis.side_count}장")
            m3.metric(f"{active_format} 금제 위반", f"{len(analysis.banlist_violations)}건")
            starter_prob = analysis.opening_5.get("starter_1plus", 0.0) * 100
            m4.metric("선공 5장 초동 확률", f"{starter_prob:.1f}%")

            if analysis.banlist_violations:
                st.error(
                    "\n".join(f"- {v}" for v in analysis.banlist_violations),
                    title=f"{active_format} 금제 리스트 위반 감지",
                    icon=":material/gavel:",
                )
            elif analysis.main_count > 0:
                st.success(
                    f"인식된 카드 기준 {active_format} 금지·제한 매수 위반이 없습니다.",
                    title=f"{active_format} 금제 통과",
                    icon=":material/verified:",
                )

            if analysis.size_warnings:
                st.warning("\n".join(f"- {w}" for w in analysis.size_warnings), title="덱 매수 규정 안내")

            if analysis.unknown_passcodes:
                with st.container(horizontal=True, vertical_alignment="center"):
                    st.info(
                        f"로컬 카탈로그에 없는 `.ydk` 패스코드 {len(analysis.unknown_passcodes)}종이 있습니다.",
                        title="미등록 카드 ID 발견",
                    )
                    if st.button("YGOPRODeck API로 미등록 카드 가져오기", icon=":material/cloud_download:"):
                        with st.spinner("YGOPRODeck API에서 카드 정보 조회 중..."):
                            client = YGOPRODeckClient(timeout=10)
                            fetched = client.fetch_cards_by_ids(analysis.unknown_passcodes)
                            if fetched:
                                out_path = game_raw_dir / "ygoprodeck_cards.json"
                                _, added_cnt, total_cnt = client.merge_and_save_cards(fetched, out_path)
                                clear_runtime_caches()
                                st.success(f"{added_cnt}장 병합 저장 완료 (총 {total_cnt}장). 다시 분석합니다.")
                                st.rerun()
                            else:
                                st.warning("API에서 일치하는 카드를 가져오지 못했습니다.")

            chart_col1, chart_col2 = st.columns(2)
            with chart_col1:
                comp_df = pd.DataFrame(
                    [
                        {"구분": "몬스터", "매수": analysis.monster_count},
                        {"구분": "마법", "매수": analysis.spell_count},
                        {"구분": "함정", "매수": analysis.trap_count},
                        {"구분": "패트랩", "매수": analysis.handtrap_count},
                        {"구분": "케어/범용", "매수": analysis.care_staple_count},
                        {"구분": "엑스트라", "매수": analysis.extra_count},
                    ]
                )
                st.echarts_chart(
                    {
                        "tooltip": {"trigger": "axis"},
                        "dataset": {"source": comp_df},
                        "xAxis": {"type": "category"},
                        "yAxis": {"type": "value", "name": "장"},
                        "series": [{"type": "bar", "name": "매수", "encode": {"x": "구분", "y": "매수"}}],
                    },
                    height=300,
                    key="deck_composition_chart",
                    alt="메인 및 엑스트라 덱 카드 유형별 매수 분포 막대 차트",
                )

            with chart_col2:
                with st.container(border=True):
                    st.markdown("**초기하분포 첫 패 확률 시뮬레이터**")
                    sim_c1, sim_c2, sim_c3, sim_c4 = st.columns(4)
                    sim_deck = sim_c1.number_input(
                        "덱 매수",
                        min_value=40,
                        max_value=60,
                        value=max(40, min(60, analysis.main_count or 40)),
                        key="sim_deck_size",
                    )
                    sim_starters = sim_c2.number_input(
                        "초동 카드 수",
                        min_value=0,
                        max_value=30,
                        value=min(30, max(0, analysis.starter_estimate or 12)),
                        key="sim_starters",
                    )
                    sim_handtraps = sim_c3.number_input(
                        "패트랩 수",
                        min_value=0,
                        max_value=30,
                        value=min(30, max(0, analysis.handtrap_count or 12)),
                        key="sim_handtraps",
                    )
                    sim_bricks = sim_c4.number_input(
                        "호감패 수",
                        min_value=0,
                        max_value=15,
                        value=2,
                        key="sim_bricks",
                    )

                    p5 = compute_opening_hand_metrics(int(sim_deck), int(sim_starters), int(sim_handtraps), int(sim_bricks), 5)
                    p6 = compute_opening_hand_metrics(int(sim_deck), int(sim_starters), int(sim_handtraps), int(sim_bricks), 6)
                    prob_df = pd.DataFrame(
                        [
                            {"지표": "초동 1장+", "선공 5장(%)": round(p5["starter_1plus"] * 100, 1), "후공 6장(%)": round(p6["starter_1plus"] * 100, 1)},
                            {"지표": "패트랩 1장+", "선공 5장(%)": round(p5["handtrap_1plus"] * 100, 1), "후공 6장(%)": round(p6["handtrap_1plus"] * 100, 1)},
                            {"지표": "패트랩 2장+", "선공 5장(%)": round(p5["handtrap_2plus"] * 100, 1), "후공 6장(%)": round(p6["handtrap_2plus"] * 100, 1)},
                            {"지표": "호감패 0장", "선공 5장(%)": round(p5["brick_0"] * 100, 1), "후공 6장(%)": round(p6["brick_0"] * 100, 1)},
                        ]
                    )
                    st.echarts_chart(
                        {
                            "legend": {"top": 0},
                            "tooltip": {"trigger": "axis", "valueFormatter": "%.1f%%"},
                            "dataset": {"source": prob_df},
                            "xAxis": {"type": "category"},
                            "yAxis": {"type": "value", "max": 100, "name": "%"},
                            "series": [
                                {"type": "bar", "name": "선공 5장(%)", "encode": {"x": "지표", "y": "선공 5장(%)"}},
                                {"type": "bar", "name": "후공 6장(%)", "encode": {"x": "지표", "y": "후공 6장(%)"}},
                            ],
                        },
                        height=225,
                        key="deck_hypergeo_chart",
                        alt="선공 5장과 후공 6장의 초동·패트랩·호감패 회피 초기하분포 확률 비교 차트",
                    )

            if analysis.cards:
                cards_df = pd.DataFrame(
                    [
                        {
                            "구분": r.section.upper(),
                            "카드명": r.display_name,
                            "영문명": r.name_en or "-",
                            "유형": r.card_type,
                            "역할": r.role,
                            "매수": r.count,
                            f"{active_format} 금제": r.ban_status,
                            "금제 위반": r.violation,
                        }
                        for r in analysis.cards
                    ]
                )
                st.dataframe(
                    cards_df,
                    width="stretch",
                    hide_index=True,
                    column_config={
                        "금제 위반": st.column_config.CheckboxColumn("금제 위반"),
                    },
                    alt="파싱된 덱 리스트 카드별 매수, 역할, 금제 상태 테이블",
                )

                if st.button(
                    "이 덱을 AI 코치에게 진단받기",
                    icon=":material/chat:",
                    type="primary",
                    key="deck_send_to_coach",
                ):
                    st.session_state.pending_chat_prompt = build_deck_coach_prompt(analysis)
                    st.switch_page("app_pages/chat.py")

    if tab_chain.open:
        with tab_chain:
            st.subheader("유희왕 체인 스택 빌더 & 역순 해결 시뮬레이터", icon=":material/account_tree:")
            preset_col, reset_col = st.columns([4, 1], vertical_alignment="bottom")
            chosen_preset = preset_col.pills(
                "대표 체인 시나리오 프리셋",
                list(CHAIN_PRESETS.keys()),
                key="chain_preset_pills",
            )
            if chosen_preset and st.session_state.get("last_chain_preset") != chosen_preset:
                st.session_state.last_chain_preset = chosen_preset
                st.session_state.chain_links_state = [dict(item) for item in CHAIN_PRESETS[chosen_preset]]
                st.rerun()

            if reset_col.button("체인 초기화", icon=":material/delete:", width="stretch", key="chain_clear_btn"):
                st.session_state.chain_links_state = []
                st.session_state.last_chain_preset = None
                st.rerun()

            catalog_names = ["직접 입력"] + sorted(
                {
                    str(c.get("name_kr") or c.get("name_en") or "").strip()
                    for c in catalog_cards
                    if c.get("name_kr") or c.get("name_en")
                }
            )
            catalog_by_label = {
                str(c.get("name_kr") or c.get("name_en") or "").strip(): c
                for c in catalog_cards
            }

            with st.container(border=True):
                st.markdown("**새 체인 링크 추가**")
                add_c1, add_c2, add_c3 = st.columns([2, 2, 1], vertical_alignment="bottom")
                picked_card = add_c1.selectbox("카탈로그 카드 선택", options=catalog_names, key="chain_card_pick")
                picked_meta = catalog_by_label.get(picked_card, {})
                default_name = "" if picked_card == "직접 입력" else picked_card
                custom_name = add_c2.text_input(
                    "발동 카드명",
                    value=default_name,
                    placeholder="예: 하루 우라라, 신의 심판",
                    key="chain_custom_name",
                )
                controller = add_c3.segmented_control(
                    "발동 플레이어",
                    options=["자신", "상대"],
                    default="자신",
                    key="chain_controller",
                    width="stretch",
                )

                add_c4, add_c5, add_c6 = st.columns([1, 2, 1], vertical_alignment="bottom")
                inferred_ss = infer_spell_speed(
                    str(picked_meta.get("card_type") or ""),
                    str(picked_meta.get("desc") or ""),
                )
                spell_speed = add_c4.segmented_control(
                    "스펠 스피드",
                    options=[1, 2, 3],
                    default=inferred_ss,
                    format_func=lambda s: f"SS{s}",
                    key="chain_ss_pick",
                    width="stretch",
                )
                effect_note = add_c5.text_input(
                    "효과 / 대상 메모",
                    placeholder="예: 패에서 버리고 발동 / 상대 묘지 우라라 제외",
                    key="chain_effect_note",
                )
                optional_when = add_c6.checkbox("'~때 ~할 수 있다' 임의 효과", key="chain_optional_when")

                if st.button("체인 링크 추가", icon=":material/add_circle:", type="primary", key="chain_add_btn"):
                    card_title = (custom_name or "").strip() or (picked_card if picked_card != "직접 입력" else "")
                    if not card_title:
                        st.warning("발동 카드명을 입력하거나 카드를 선택해 주세요.")
                    else:
                        st.session_state.chain_links_state.append(
                            {
                                "card_name": card_title,
                                "card_type": str(picked_meta.get("card_type") or "Effect Monster"),
                                "spell_speed": int(spell_speed or inferred_ss),
                                "controller": controller or "자신",
                                "is_optional_when": bool(optional_when),
                                "effect_note": (effect_note or "").strip(),
                            }
                        )
                        st.rerun()

            links = [
                ChainLink(position=idx, **item)
                for idx, item in enumerate(st.session_state.chain_links_state, start=1)
            ]

            if links:
                st.markdown("**현재 발동 체인 스택 (발동 순서)**")
                for idx, link in enumerate(links):
                    with st.container(border=True, key=f"chain_row_{idx}_{link.card_name}"):
                        rc1, rc2 = st.columns([6, 1], vertical_alignment="center")
                        with rc1:
                            opt_badge = " · :yellow-badge[임의(~때)]" if link.is_optional_when else ""
                            st.markdown(
                                f"**체인 {link.position}** · `{link.controller}` · **{link.card_name}** "
                                f"(:blue-badge[SS{link.spell_speed}]{opt_badge})"
                            )
                            if link.effect_note:
                                st.caption(link.effect_note)
                        with rc2:
                            if st.button("", icon=":material/close:", type="tertiary", key=f"del_link_{idx}", help="이 체인 제거"):
                                st.session_state.chain_links_state.pop(idx)
                                st.rerun()

                sim = simulate_chain(links)
                if sim.is_valid:
                    st.success("스펠 스피드 및 체인 연결 규칙을 충족하는 적법한 체인입니다.", title="체인 규칙 검증 통과", icon=":material/check_circle:")
                else:
                    st.error("\n".join(f"- {e}" for e in sim.errors), title="불법 체인 감지 (스펠 스피드 위반)", icon=":material/error:")

                if sim.warnings:
                    st.warning("\n".join(f"- {w}" for w in sim.warnings), title="실전 체인 재정 주의 포인트")

                viz_col1, viz_col2 = st.columns([3, 2], vertical_alignment="top")
                with viz_col1:
                    st.markdown("**체인 발동 및 역순 해결 흐름도**")
                    st.mermaid_chart(
                        sanitize_mermaid_for_streamlit(sim.mermaid_diagram),
                        alt="유희왕 체인 발동 순서와 역순 해결 순서를 나타내는 흐름도",
                    )
                with viz_col2:
                    st.markdown("**역순 해결 순서 (FILO)**")
                    for step in sim.resolution_steps:
                        with st.container(border=True):
                            st.markdown(
                                f"**해결 {step['order']} → 체인 {step['chain_link']} ({step['card_name']})**"
                            )
                            st.caption(f"플레이어: {step['controller']} · SS{step['spell_speed']} · {step['effect_note']}")

                if st.button(
                    "이 체인 상황을 AI 룰 코치에게 판정받기",
                    icon=":material/chat:",
                    type="primary",
                    key="chain_send_to_coach",
                ):
                    st.session_state.pending_chat_prompt = build_chain_ruling_prompt(sim)
                    st.switch_page("app_pages/chat.py")
            else:
                st.info("위에서 프리셋을 선택하거나 체인 링크를 추가해 역순 해결 흐름을 시뮬레이션해 보세요.", title="체인 스택 비어 있음")


def _render_mtg_tools() -> None:
    if "mtg_deck_text_input" not in st.session_state:
        st.session_state.mtg_deck_text_input = SAMPLE_MTG_DECKS["Modern"]
    if "mtg_stack_items_state" not in st.session_state:
        st.session_state.mtg_stack_items_state = [
            dict(item) for item in MTG_STACK_PRESETS["번개 → 주문 무효화 → 강제 의지"]
        ]

    st.title("MTG · 덱 분석 & 스택·우선권 시뮬레이터", icon=":material/construction:")
    st.caption(
        "Standard · Modern · Commander 포맷 적법성/싱글톤 검사, 마나 커브, 초기하분포 7장 핸드 대지 확률, "
        "스택(LIFO) & 우선권 시뮬레이터"
    )

    tab_deck, tab_stack = st.tabs(
        ["MTG 덱 분석 & 마나 커브", "MTG 스택 & 우선권 시뮬레이터"],
        on_change="rerun",
    )

    if tab_deck.open:
        with tab_deck:
            with st.container(border=True):
                top_c1, top_c2, top_c3 = st.columns([2, 1, 1], vertical_alignment="bottom")
                uploaded_txt = top_c1.file_uploader(
                    "MTG 덱리스트 파일 업로드 (.txt / .dec)",
                    type=["txt", "dec"],
                    key="mtg_deck_uploader",
                )
                picked_fmt = top_c2.segmented_control(
                    "포맷 선택",
                    options=["Standard", "Modern", "Commander"],
                    default="Modern",
                    key="mtg_deck_format",
                    width="stretch",
                )
                active_format = picked_fmt if picked_fmt in ("Standard", "Modern", "Commander") else "Modern"
                if top_c3.button(
                    f"{active_format} 샘플 덱 불러오기",
                    icon=":material/restart_alt:",
                    width="stretch",
                    key="mtg_sample_btn",
                ):
                    st.session_state.mtg_deck_text_input = SAMPLE_MTG_DECKS[active_format]
                    st.rerun()

                if uploaded_txt is not None:
                    sig = f"{uploaded_txt.name}_{uploaded_txt.size}"
                    if st.session_state.get("last_mtg_txt_sig") != sig:
                        st.session_state.last_mtg_txt_sig = sig
                        st.session_state.mtg_deck_text_input = uploaded_txt.getvalue().decode("utf-8", errors="ignore")

                deck_raw = st.text_area(
                    "MTG 덱리스트 입력 (Arena/Moxfield 형식 예: '4 Lightning Bolt', 'Commander', 'Sideboard')",
                    height=175,
                    key="mtg_deck_text_input",
                )

            analysis = analyze_mtg_deck(deck_raw, catalog_cards, deck_format=active_format)

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("메인 / 커맨더", f"{analysis.main_count} / {analysis.commander_count}장")
            m2.metric("대지 / 평균 CMC", f"{analysis.land_count}장 · {analysis.avg_cmc:.2f}")
            m3.metric(f"{active_format} 적법성 위반", f"{len(analysis.legality_violations)}건")
            keep_prob = analysis.opening_7.get("lands_2_to_4", 0.0) * 100
            m4.metric("첫 패 7장 대지 2~4장", f"{keep_prob:.1f}%")

            if analysis.legality_violations:
                st.error(
                    "\n".join(f"- {v}" for v in analysis.legality_violations),
                    title=f"{active_format} 포맷 규칙 / 매수 / 색 정체성 위반 감지",
                    icon=":material/gavel:",
                )
            elif analysis.main_count > 0:
                st.success(
                    f"인식된 카드 기준 {active_format} 포맷 적법성 및 매수 제한을 충족합니다.",
                    title=f"{active_format} 검증 통과",
                    icon=":material/verified:",
                )

            if analysis.size_warnings:
                st.warning("\n".join(f"- {w}" for w in analysis.size_warnings), title="덱 매수 규정 안내")

            chart_c1, chart_c2 = st.columns(2)
            with chart_c1:
                curve_df = pd.DataFrame(
                    [{"CMC": bucket, "매수": cnt} for bucket, cnt in analysis.mana_curve.items()]
                )
                st.echarts_chart(
                    {
                        "tooltip": {"trigger": "axis"},
                        "dataset": {"source": curve_df},
                        "xAxis": {"type": "category", "name": "마나 값"},
                        "yAxis": {"type": "value", "name": "장"},
                        "series": [{"type": "bar", "name": "주문 매수", "encode": {"x": "CMC", "y": "매수"}}],
                    },
                    height=280,
                    key="mtg_mana_curve_chart",
                    alt="비대지 주문들의 마나 값(CMC)별 매수 분포 막대 차트",
                )

            with chart_c2:
                color_labels = {"W": "백(W)", "U": "청(U)", "B": "흑(B)", "R": "적(R)", "G": "녹(G)", "C": "무색(C)"}
                color_df = pd.DataFrame(
                    [{"색상": color_labels[k], "매수": v} for k, v in analysis.color_counts.items()]
                )
                st.echarts_chart(
                    {
                        "tooltip": {"trigger": "axis"},
                        "dataset": {"source": color_df},
                        "xAxis": {"type": "category"},
                        "yAxis": {"type": "value", "name": "장"},
                        "series": [{"type": "bar", "name": "색상 분포", "encode": {"x": "색상", "y": "매수"}}],
                    },
                    height=280,
                    key="mtg_color_spread_chart",
                    alt="덱에 포함된 카드들의 색상(W/U/B/R/G/C)별 분포 막대 차트",
                )

            with st.container(border=True):
                st.markdown("**초기하분포 7장/8장 첫 패 대지 · 마나 스크류 시뮬레이터**")
                sc1, sc2, sc3, sc4 = st.columns(4)
                default_deck_n = 100 if active_format == "Commander" else 60
                sim_deck = sc1.number_input(
                    "덱 매수",
                    min_value=40,
                    max_value=120,
                    value=max(40, min(120, (analysis.main_count + analysis.commander_count) or default_deck_n)),
                    key="mtg_sim_deck_size",
                )
                sim_lands = sc2.number_input(
                    "대지 매수",
                    min_value=0,
                    max_value=60,
                    value=min(60, max(0, analysis.land_count or (37 if active_format == "Commander" else 24))),
                    key="mtg_sim_lands",
                )
                sim_early = sc3.number_input(
                    "초반 주문(CMC≤2)",
                    min_value=0,
                    max_value=50,
                    value=16,
                    key="mtg_sim_early",
                )
                sim_inter = sc4.number_input(
                    "상호작용(카운터·제거)",
                    min_value=0,
                    max_value=40,
                    value=12,
                    key="mtg_sim_interaction",
                )

                p7 = compute_mtg_opening_hand_metrics(int(sim_deck), int(sim_lands), int(sim_early), int(sim_inter), 7)
                p8 = compute_mtg_opening_hand_metrics(int(sim_deck), int(sim_lands), int(sim_early), int(sim_inter), 8)
                prob_df = pd.DataFrame(
                    [
                        {"지표": "대지 2~4장(안정)", "선공 7장(%)": round(p7["lands_2_to_4"] * 100, 1), "후공 8장(%)": round(p8["lands_2_to_4"] * 100, 1)},
                        {"지표": "스크류(대지 0~1)", "선공 7장(%)": round(p7["land_screw_0_1"] * 100, 1), "후공 8장(%)": round(p8["land_screw_0_1"] * 100, 1)},
                        {"지표": "플러드(대지 5+)", "선공 7장(%)": round(p7["land_flood_5plus"] * 100, 1), "후공 8장(%)": round(p8["land_flood_5plus"] * 100, 1)},
                        {"지표": "초반 주문 1장+", "선공 7장(%)": round(p7["early_play_1plus"] * 100, 1), "후공 8장(%)": round(p8["early_play_1plus"] * 100, 1)},
                        {"지표": "상호작용 1장+", "선공 7장(%)": round(p7["interaction_1plus"] * 100, 1), "후공 8장(%)": round(p8["interaction_1plus"] * 100, 1)},
                    ]
                )
                st.echarts_chart(
                    {
                        "legend": {"top": 0},
                        "tooltip": {"trigger": "axis", "valueFormatter": "%.1f%%"},
                        "dataset": {"source": prob_df},
                        "xAxis": {"type": "category"},
                        "yAxis": {"type": "value", "max": 100, "name": "%"},
                        "series": [
                            {"type": "bar", "name": "선공 7장(%)", "encode": {"x": "지표", "y": "선공 7장(%)"}},
                            {"type": "bar", "name": "후공 8장(%)", "encode": {"x": "지표", "y": "후공 8장(%)"}},
                        ],
                    },
                    height=240,
                    key="mtg_hypergeo_chart",
                    alt="선공 7장과 후공 8장의 적정 대지, 마나 스크류/플러드, 초반 주문 확률 비교 차트",
                )

            if analysis.cards:
                cards_df = pd.DataFrame(
                    [
                        {
                            "구분": r.section.upper(),
                            "카드명": r.display_name,
                            "마나 비용": r.mana_cost or "-",
                            "CMC": r.cmc,
                            "유형": r.card_type,
                            "매수": r.count,
                            f"{active_format}": r.legality,
                            "위반": r.violation,
                        }
                        for r in analysis.cards
                    ]
                )
                st.dataframe(
                    cards_df,
                    width="stretch",
                    hide_index=True,
                    column_config={"위반": st.column_config.CheckboxColumn("위반")},
                    alt="파싱된 MTG 덱리스트 카드별 마나 비용, 유형, 포맷 적법성 테이블",
                )

                if st.button(
                    "이 MTG 덱을 AI 코치에게 진단받기",
                    icon=":material/chat:",
                    type="primary",
                    key="mtg_deck_send_to_coach",
                ):
                    st.session_state.pending_chat_prompt = build_mtg_deck_coach_prompt(analysis)
                    st.switch_page("app_pages/chat.py")

    if tab_stack.open:
        with tab_stack:
            st.subheader("MTG 스택(LIFO) 빌더 & 우선권 시뮬레이터", icon=":material/account_tree:")
            preset_col, reset_col = st.columns([4, 1], vertical_alignment="bottom")
            chosen_preset = preset_col.pills(
                "대표 MTG 스택 시나리오 프리셋",
                list(MTG_STACK_PRESETS.keys()),
                key="mtg_stack_preset_pills",
            )
            if chosen_preset and st.session_state.get("last_mtg_stack_preset") != chosen_preset:
                st.session_state.last_mtg_stack_preset = chosen_preset
                st.session_state.mtg_stack_items_state = [dict(item) for item in MTG_STACK_PRESETS[chosen_preset]]
                st.rerun()

            if reset_col.button("스택 초기화", icon=":material/delete:", width="stretch", key="mtg_stack_clear_btn"):
                st.session_state.mtg_stack_items_state = []
                st.session_state.last_mtg_stack_preset = None
                st.rerun()

            catalog_names = ["직접 입력"] + sorted(
                {
                    str(c.get("name_kr") or c.get("name_en") or "").strip()
                    for c in catalog_cards
                    if c.get("name_kr") or c.get("name_en")
                }
            )
            catalog_by_label = {
                str(c.get("name_kr") or c.get("name_en") or "").strip(): c
                for c in catalog_cards
            }

            with st.container(border=True):
                st.markdown("**새 스택 항목 추가**")
                a1, a2, a3 = st.columns([2, 2, 1], vertical_alignment="bottom")
                picked_card = a1.selectbox("카탈로그 카드 선택", options=catalog_names, key="mtg_stack_card_pick")
                picked_meta = catalog_by_label.get(picked_card, {})
                default_name = "" if picked_card == "직접 입력" else picked_card
                custom_name = a2.text_input(
                    "발동 카드 / 능력명",
                    value=default_name,
                    placeholder="예: Lightning Bolt, Counterspell",
                    key="mtg_stack_custom_name",
                )
                controller = a3.segmented_control(
                    "조종자",
                    options=["자신", "상대"],
                    default="자신",
                    key="mtg_stack_controller",
                    width="stretch",
                )

                a4, a5, a6 = st.columns([2, 2, 1], vertical_alignment="bottom")
                inferred_speed = infer_mtg_speed(
                    str(picked_meta.get("card_type") or ""),
                    str(picked_meta.get("desc") or ""),
                )
                picked_speed = a4.segmented_control(
                    "발동 타이밍",
                    options=["Instant / Flash", "Sorcery Speed", "Activated / Triggered Ability"],
                    default=inferred_speed,
                    key="mtg_stack_speed_pick",
                    width="stretch",
                )
                effect_note = a5.text_input(
                    "대상 / 효과 메모",
                    placeholder="예: 스택 위의 Counterspell 대상 무효화",
                    key="mtg_stack_effect_note",
                )
                is_uncounterable = a6.checkbox("무효화 불가", key="mtg_stack_uncounterable")

                if st.button("스택에 적재", icon=":material/add_circle:", type="primary", key="mtg_stack_add_btn"):
                    title = (custom_name or "").strip() or (picked_card if picked_card != "직접 입력" else "")
                    if not title:
                        st.warning("카드명 또는 능력 이름을 입력해 주세요.")
                    else:
                        st.session_state.mtg_stack_items_state.append(
                            {
                                "card_name": title,
                                "speed": picked_speed or inferred_speed,
                                "controller": controller or "자신",
                                "mana_cost": str(picked_meta.get("mana_cost") or ""),
                                "is_uncounterable": bool(is_uncounterable),
                                "effect_note": (effect_note or "").strip(),
                            }
                        )
                        st.rerun()

            items = [
                StackItem(position=idx, **item)
                for idx, item in enumerate(st.session_state.mtg_stack_items_state, start=1)
            ]

            if items:
                st.markdown("**현재 스택 순서 (아래 → 위)**")
                for idx, item in enumerate(items):
                    with st.container(border=True, key=f"mtg_stack_row_{idx}_{item.card_name}"):
                        rc1, rc2 = st.columns([6, 1], vertical_alignment="center")
                        with rc1:
                            unc_badge = " · :yellow-badge[무효화 불가]" if item.is_uncounterable else ""
                            st.markdown(
                                f"**스택 #{item.position}** · `{item.controller}` · **{item.card_name}** "
                                f"(:blue-badge[{item.speed}]{unc_badge})"
                            )
                            if item.effect_note:
                                st.caption(item.effect_note)
                        with rc2:
                            if st.button("", icon=":material/close:", type="tertiary", key=f"mtg_del_stack_{idx}", help="이 항목 제거"):
                                st.session_state.mtg_stack_items_state.pop(idx)
                                st.rerun()

                sim = simulate_mtg_stack(items)
                if sim.is_valid:
                    st.success("우선권 및 발동 타이밍 규칙을 충족하는 적법한 스택입니다.", title="스택 규칙 검증 통과", icon=":material/check_circle:")
                else:
                    st.error("\n".join(f"- {e}" for e in sim.errors), title="불법 발동 타이밍 감지", icon=":material/error:")

                if sim.warnings:
                    st.warning("\n".join(f"- {w}" for w in sim.warnings), title="실전 스택·SBA 주의 포인트")

                viz1, viz2 = st.columns([3, 2], vertical_alignment="top")
                with viz1:
                    st.markdown("**스택 적재 및 LIFO 해결 흐름도**")
                    st.mermaid_chart(
                        sanitize_mermaid_for_streamlit(sim.mermaid_diagram),
                        alt="MTG 스택 적재 순서와 LIFO 역순 해결 및 우선권 체크 흐름도",
                    )
                with viz2:
                    st.markdown("**LIFO 해결 순서**")
                    for step in sim.resolution_steps:
                        with st.container(border=True):
                            st.markdown(f"**해결 {step['order']} → #{step['stack_pos']} ({step['card_name']})**")
                            st.caption(f"조종자: {step['controller']} · {step['speed']} · {step['effect_note']}")

                if st.button(
                    "이 스택 상황을 AI 룰 코치에게 판정받기",
                    icon=":material/chat:",
                    type="primary",
                    key="mtg_stack_send_to_coach",
                ):
                    st.session_state.pending_chat_prompt = build_mtg_stack_ruling_prompt(sim)
                    st.switch_page("app_pages/chat.py")
            else:
                st.info("위에서 프리셋을 선택하거나 항목을 추가해 스택 LIFO 해결 흐름을 시뮬레이션해 보세요.", title="스택 비어 있음")


def _render_pokemon_tools() -> None:
    if "pkmn_deck_text_input" not in st.session_state:
        st.session_state.pkmn_deck_text_input = SAMPLE_POKEMON_DECKS["Standard"]
    if "pkmn_turn_actions_state" not in st.session_state:
        default_preset = POKEMON_TURN_PRESETS["리자몽 ex 2턴 사탕 진화 & 연옥 지배"]
        st.session_state.pkmn_turn_actions_state = [dict(item) for item in default_preset["actions"]]
        st.session_state.pkmn_turn1_first = bool(default_preset["is_turn1_going_first"])

    st.title("포켓몬 TCG · 60장 덱 분석 & 턴 룰·데미지 시뮬레이터", icon=":material/construction:")
    st.caption(
        "Standard · Expanded 60장/ACE SPEC/기본 포켓몬/레귤레이션 검증, 멀리건 & 프라이즈 트랩 확률, "
        "선공 1턴·서포트 1장 제한 & 테라스탈 데미지 계산기"
    )

    tab_deck, tab_turn = st.tabs(
        ["포켓몬 60장 덱 분석 & 멀리건·프라이즈", "턴 액션 룰 검증 & 데미지 계산기"],
        on_change="rerun",
    )

    if tab_deck.open:
        with tab_deck:
            with st.container(border=True):
                top_c1, top_c2, top_c3 = st.columns([2, 1, 1], vertical_alignment="bottom")
                uploaded_txt = top_c1.file_uploader(
                    "포켓몬 덱리스트 파일 업로드 (.txt)",
                    type=["txt"],
                    key="pkmn_deck_uploader",
                )
                picked_fmt = top_c2.segmented_control(
                    "포맷 선택",
                    options=["Standard", "Expanded"],
                    default="Standard",
                    key="pkmn_deck_format",
                    width="stretch",
                )
                active_format = "Expanded" if picked_fmt == "Expanded" else "Standard"
                if top_c3.button(
                    f"{active_format} 60장 샘플 불러오기",
                    icon=":material/restart_alt:",
                    width="stretch",
                    key="pkmn_sample_btn",
                ):
                    st.session_state.pkmn_deck_text_input = SAMPLE_POKEMON_DECKS[active_format]
                    st.rerun()

                if uploaded_txt is not None:
                    sig = f"{uploaded_txt.name}_{uploaded_txt.size}"
                    if st.session_state.get("last_pkmn_txt_sig") != sig:
                        st.session_state.last_pkmn_txt_sig = sig
                        st.session_state.pkmn_deck_text_input = uploaded_txt.getvalue().decode("utf-8", errors="ignore")

                deck_raw = st.text_area(
                    "PTCGL / Limitless / 한국어 덱리스트 입력 (예: '3 Charizard ex OBF 125', '4x 네스트볼')",
                    height=180,
                    key="pkmn_deck_text_input",
                )

            analysis = analyze_pokemon_deck(deck_raw, catalog_cards, deck_format=active_format)

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("총 덱 매수", f"{analysis.total_count} / 60장")
            m2.metric("기본 포켓몬 / ACE SPEC", f"{analysis.basic_pokemon_count}장 · {analysis.ace_spec_count}/1")
            m3.metric(f"{active_format} 위반", f"{len(analysis.legality_violations)}건")
            mull_pct = analysis.opening_7.get("mulligan_rate", 0.0) * 100
            m4.metric("첫 패 7장 멀리건율", f"{mull_pct:.1f}%")

            if analysis.legality_violations:
                st.error(
                    "\n".join(f"- {v}" for v in analysis.legality_violations),
                    title=f"{active_format} 덱 규정 위반 감지",
                    icon=":material/gavel:",
                )
            elif analysis.total_count > 0:
                st.success(
                    f"인식된 카드 기준 {active_format} 4장 상한 · ACE SPEC 1장 · 레귤레이션 규정을 통과했습니다.",
                    title=f"{active_format} 검증 통과",
                    icon=":material/verified:",
                )

            if analysis.size_warnings:
                st.warning("\n".join(f"- {w}" for w in analysis.size_warnings), title="덱 매수 · 기본 포켓몬 안내")

            chart_c1, chart_c2 = st.columns(2)
            with chart_c1:
                comp_df = pd.DataFrame(
                    [
                        {"구분": "포켓몬(전체)", "매수": analysis.pokemon_count},
                        {"구분": "기본 포켓몬", "매수": analysis.basic_pokemon_count},
                        {"구분": "트레이너스", "매수": analysis.trainer_count},
                        {"구분": "서포트", "매수": analysis.supporter_count},
                        {"구분": "아이템", "매수": analysis.item_count},
                        {"구분": "에너지", "매수": analysis.energy_count},
                    ]
                )
                st.echarts_chart(
                    {
                        "tooltip": {"trigger": "axis"},
                        "dataset": {"source": comp_df},
                        "xAxis": {"type": "category"},
                        "yAxis": {"type": "value", "name": "장"},
                        "series": [{"type": "bar", "name": "매수", "encode": {"x": "구분", "y": "매수"}}],
                    },
                    height=280,
                    key="pkmn_comp_chart",
                    alt="포켓몬, 기본 포켓몬, 트레이너스, 서포트, 아이템, 에너지 매수 분포 막대 차트",
                )

            with chart_c2:
                reg_df = pd.DataFrame(
                    [{"레귤레이션": k, "매수": v} for k, v in analysis.regulation_counts.items()]
                )
                st.echarts_chart(
                    {
                        "tooltip": {"trigger": "axis"},
                        "dataset": {"source": reg_df},
                        "xAxis": {"type": "category"},
                        "yAxis": {"type": "value", "name": "장"},
                        "series": [{"type": "bar", "name": "매수", "encode": {"x": "레귤레이션", "y": "매수"}}],
                    },
                    height=280,
                    key="pkmn_reg_chart",
                    alt="덱에 포함된 카드들의 레귤레이션 마크(G, H, I) 분포 막대 차트",
                )

            with st.container(border=True):
                st.markdown("**초기하분포 7장 첫 패 멀리건 · 6장 프라이즈 트랩 시뮬레이터**")
                sc1, sc2, sc3, sc4 = st.columns(4)
                sim_basics = sc1.number_input(
                    "기본 포켓몬 수",
                    min_value=1,
                    max_value=30,
                    value=max(1, min(30, analysis.basic_pokemon_count or 10)),
                    key="pkmn_sim_basics",
                )
                sim_supporters = sc2.number_input(
                    "서포트 수",
                    min_value=0,
                    max_value=25,
                    value=min(25, max(0, analysis.supporter_count or 11)),
                    key="pkmn_sim_supporters",
                )
                sim_balls = sc3.number_input(
                    "볼 서치(아이템) 수",
                    min_value=0,
                    max_value=20,
                    value=8,
                    key="pkmn_sim_balls",
                )
                sim_energies = sc4.number_input(
                    "에너지 수",
                    min_value=0,
                    max_value=30,
                    value=min(30, max(0, analysis.energy_count or 10)),
                    key="pkmn_sim_energies",
                )

                o7, prizes = compute_pokemon_hand_and_prize_metrics(
                    deck_size=60,
                    basics=int(sim_basics),
                    supporters=int(sim_supporters),
                    balls=int(sim_balls),
                    energies=int(sim_energies),
                )
                prob_df = pd.DataFrame(
                    [
                        {"지표": "기본 포켓몬 1장+", "확률(%)": round(o7["basic_1plus"] * 100, 1)},
                        {"지표": "멀리건(기본 0장)", "확률(%)": round(o7["mulligan_rate"] * 100, 1)},
                        {"지표": "서포트 1장+", "확률(%)": round(o7["supporter_1plus"] * 100, 1)},
                        {"지표": "볼 서치 1장+", "확률(%)": round(o7["ball_search_1plus"] * 100, 1)},
                        {"지표": "1장 투입 프라이즈행", "확률(%)": round(prizes["copy_1_prized"] * 100, 1)},
                        {"지표": "2장 투입 중 1+ 프라이즈", "확률(%)": round(prizes["copy_2_any_prized"] * 100, 1)},
                    ]
                )
                st.echarts_chart(
                    {
                        "tooltip": {"trigger": "axis", "valueFormatter": "%.1f%%"},
                        "dataset": {"source": prob_df},
                        "xAxis": {"type": "category"},
                        "yAxis": {"type": "value", "max": 100, "name": "%"},
                        "series": [{"type": "bar", "name": "확률(%)", "encode": {"x": "지표", "y": "확률(%)"}}],
                    },
                    height=230,
                    key="pkmn_prob_chart",
                    alt="7장 첫 패 멀리건율, 서포트·볼 서치 확률 및 6장 프라이즈 트랩 확률 차트",
                )

            if analysis.cards:
                cards_df = pd.DataFrame(
                    [
                        {
                            "카드명": r.display_name,
                            "구분": r.supertype,
                            "세부": ", ".join(r.subtypes) or "-",
                            "HP": r.hp or "-",
                            "레귤레이션": r.regulation_mark or "-",
                            "매수": r.count,
                            f"{active_format}": r.legality,
                            "위반": r.violation,
                        }
                        for r in analysis.cards
                    ]
                )
                st.dataframe(
                    cards_df,
                    width="stretch",
                    hide_index=True,
                    column_config={"위반": st.column_config.CheckboxColumn("위반")},
                    alt="파싱된 포켓몬 덱리스트 카드별 구분, HP, 레귤레이션, 적법성 테이블",
                )

                if st.button(
                    "이 포켓몬 덱을 AI 코치에게 진단받기",
                    icon=":material/chat:",
                    type="primary",
                    key="pkmn_deck_send_to_coach",
                ):
                    st.session_state.pending_chat_prompt = build_pokemon_deck_coach_prompt(analysis)
                    st.switch_page("app_pages/chat.py")

    if tab_turn.open:
        with tab_turn:
            st.subheader("포켓몬 TCG 턴 액션 룰 검증 & 데미지 계산기", icon=":material/account_tree:")
            preset_col, reset_col = st.columns([4, 1], vertical_alignment="bottom")
            chosen_preset = preset_col.pills(
                "대표 턴 시나리오 프리셋",
                list(POKEMON_TURN_PRESETS.keys()),
                key="pkmn_turn_preset_pills",
            )
            if chosen_preset and st.session_state.get("last_pkmn_turn_preset") != chosen_preset:
                st.session_state.last_pkmn_turn_preset = chosen_preset
                preset_obj = POKEMON_TURN_PRESETS[chosen_preset]
                st.session_state.pkmn_turn_actions_state = [dict(item) for item in preset_obj["actions"]]
                st.session_state.pkmn_turn1_first = bool(preset_obj["is_turn1_going_first"])
                st.rerun()

            if reset_col.button("액션 초기화", icon=":material/delete:", width="stretch", key="pkmn_turn_clear_btn"):
                st.session_state.pkmn_turn_actions_state = []
                st.session_state.last_pkmn_turn_preset = None
                st.rerun()

            turn1_first = st.toggle(
                "선공 첫 번째 차례 (서포트·진화·공격 불가)",
                key="pkmn_turn1_first",
            )

            with st.container(border=True):
                st.markdown("**새 턴 액션 추가**")
                a1, a2, a3 = st.columns([2, 2, 2], vertical_alignment="bottom")
                act_name = a1.text_input(
                    "카드 / 기술명",
                    placeholder="예: 페퍼, 이상한 사탕 → 리자몽 ex, 버닝 다크",
                    key="pkmn_act_name",
                )
                act_type = a2.selectbox(
                    "액션 종류",
                    options=[
                        "기본 배치",
                        "진화",
                        "이상한 사탕 진화",
                        "서포트",
                        "아이템",
                        "스타디움",
                        "에너지 부착",
                        "후퇴",
                        "특성",
                        "공격",
                    ],
                    key="pkmn_act_type",
                )
                act_note = a3.text_input(
                    "메모",
                    placeholder="예: 덱에서 기본 불꽃 에너지 3장 가속",
                    key="pkmn_act_note",
                )
                if st.button("턴 액션 추가", icon=":material/add_circle:", type="primary", key="pkmn_act_add_btn"):
                    if not (act_name or "").strip():
                        st.warning("카드명 또는 액션명을 입력해 주세요.")
                    else:
                        st.session_state.pkmn_turn_actions_state.append(
                            {
                                "card_name": act_name.strip(),
                                "action_type": act_type,
                                "effect_note": (act_note or "").strip(),
                            }
                        )
                        st.rerun()

            actions = [
                TurnAction(position=idx, **item)
                for idx, item in enumerate(st.session_state.pkmn_turn_actions_state, start=1)
            ]

            if actions:
                for idx, act in enumerate(actions):
                    with st.container(border=True, key=f"pkmn_act_row_{idx}_{act.card_name}"):
                        rc1, rc2 = st.columns([6, 1], vertical_alignment="center")
                        with rc1:
                            st.markdown(f"**#{act.position}** · :blue-badge[{act.action_type}] · **{act.card_name}**")
                            if act.effect_note:
                                st.caption(act.effect_note)
                        with rc2:
                            if st.button("", icon=":material/close:", type="tertiary", key=f"pkmn_del_act_{idx}", help="이 액션 제거"):
                                st.session_state.pkmn_turn_actions_state.pop(idx)
                                st.rerun()

                sim = simulate_pokemon_turn(actions, is_turn1_going_first=bool(turn1_first))
                if sim.is_valid:
                    st.success("포켓몬 TCG 턴 액션 제한 규칙을 모두 충족합니다.", title="턴 규칙 검증 통과", icon=":material/check_circle:")
                else:
                    st.error("\n".join(f"- {e}" for e in sim.errors), title="턴 규칙 위반 감지", icon=":material/error:")

                if sim.warnings:
                    st.warning("\n".join(f"- {w}" for w in sim.warnings), title="실전 턴 판정 주의 포인트")

                st.markdown("**턴 액션 진행 흐름도**")
                st.mermaid_chart(
                    sanitize_mermaid_for_streamlit(sim.mermaid_diagram),
                    alt="포켓몬 TCG 턴 내 액션 순서를 나타내는 흐름도",
                )

                if st.button(
                    "이 턴 시퀀스를 AI 룰 코치에게 판정받기",
                    icon=":material/chat:",
                    type="primary",
                    key="pkmn_turn_send_to_coach",
                ):
                    st.session_state.pending_chat_prompt = build_pokemon_turn_ruling_prompt(sim)
                    st.switch_page("app_pages/chat.py")

            with st.container(border=True):
                st.markdown("**공식 데미지 · 약점(×2) · 저항력(-30) · 테라스탈 벤치 계산기**")
                dc1, dc2, dc3, dc4 = st.columns(4)
                base_dmg = dc1.number_input("기본 데미지 / 카운터(×10)", min_value=0, max_value=600, value=180, step=10, key="pkmn_dmg_base")
                flat_bonus = dc2.number_input("추가 데미지(+)", min_value=0, max_value=300, value=0, step=10, key="pkmn_dmg_bonus")
                flat_red = dc3.number_input("데미지 경감(-)", min_value=0, max_value=200, value=0, step=10, key="pkmn_dmg_red")
                calc_mode = dc4.segmented_control(
                    "대상 위치",
                    options=["배틀필드", "벤치"],
                    default="배틀필드",
                    key="pkmn_dmg_pos",
                    width="stretch",
                )
                tc1, tc2, tc3, tc4 = st.columns(4)
                apply_weak = tc1.checkbox("약점 (×2)", key="pkmn_dmg_weak")
                apply_res = tc2.checkbox("저항력 (-30)", key="pkmn_dmg_res")
                is_tera = tc3.checkbox("대상 테라스탈(Tera)", key="pkmn_dmg_tera")
                is_counters = tc4.checkbox("데미지 카운터 올리기", key="pkmn_dmg_counters")

                dmg_res = calculate_pokemon_damage(
                    base_damage=int(base_dmg),
                    apply_weakness=bool(apply_weak),
                    apply_resistance=bool(apply_res),
                    flat_bonus=int(flat_bonus),
                    flat_reduction=int(flat_red),
                    is_bench_target=(calc_mode == "벤치"),
                    target_is_tera=bool(is_tera),
                    is_damage_counters=bool(is_counters),
                )
                st.metric(
                    "최종 적용 데미지",
                    f"{dmg_res['final_damage']} ({dmg_res['counters']} 카운터)",
                )
                st.caption(dmg_res["note"])


def _render_onepiece_tools() -> None:
    if "op_deck_text_input" not in st.session_state:
        st.session_state.op_deck_text_input = SAMPLE_ONEPIECE_DECKS["Red Zoro"]
    if "op_battle_preset_applied" not in st.session_state:
        preset = ONEPIECE_BATTLE_PRESETS["조로 리더 7000 어택 vs 5000 리더 (+2000 카운터 방어)"]
        for k, v in preset.items():
            st.session_state[f"op_b_{k}"] = v
        st.session_state.op_battle_preset_applied = True

    st.title("원피스 카드게임 · 50장 덱 분석 & 배틀·DON!! 시뮬레이터", icon=":material/construction:")
    st.caption(
        "리더 1장 + 메인 50장 규정·리더 색상 일치·금제 검사, 코스트 커브·2000카운터/브릭 비율 분석, "
        "배틀 4단계·DON!!(+1000) 파워 계산기"
    )

    tab_deck, tab_battle = st.tabs(
        ["원피스 50장 덱 분석 & 카운터 비율", "배틀·카운터 계산기 & DON!! 시뮬레이터"],
        on_change="rerun",
    )

    if tab_deck.open:
        with tab_deck:
            with st.container(border=True):
                top_c1, top_c2, top_c3 = st.columns([2, 1, 1], vertical_alignment="bottom")
                uploaded_txt = top_c1.file_uploader(
                    "OPTCGSim / 텍스트 덱리스트 업로드 (.txt)",
                    type=["txt"],
                    key="op_deck_uploader",
                )
                picked_sample = top_c2.segmented_control(
                    "샘플 덱 선택",
                    options=list(SAMPLE_ONEPIECE_DECKS.keys()),
                    default="Red Zoro",
                    key="op_sample_choice",
                    width="stretch",
                )
                if top_c3.button(
                    "샘플 50장 덱 불러오기",
                    icon=":material/restart_alt:",
                    width="stretch",
                    key="op_sample_btn",
                ):
                    chosen = picked_sample if picked_sample in SAMPLE_ONEPIECE_DECKS else "Red Zoro"
                    st.session_state.op_deck_text_input = SAMPLE_ONEPIECE_DECKS[chosen]
                    st.rerun()

                if uploaded_txt is not None:
                    sig = f"{uploaded_txt.name}_{uploaded_txt.size}"
                    if st.session_state.get("last_op_txt_sig") != sig:
                        st.session_state.last_op_txt_sig = sig
                        st.session_state.op_deck_text_input = uploaded_txt.getvalue().decode("utf-8", errors="ignore")

                deck_raw = st.text_area(
                    "원피스 덱리스트 입력 (예: '1xOP01-001', '4xOP01-016', '4x 롤로노아 조로')",
                    height=180,
                    key="op_deck_text_input",
                )

            analysis = analyze_onepiece_deck(deck_raw, catalog_cards)

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("리더 / 메인 덱", f"{analysis.leader_count}/1 · {analysis.main_count}/50장")
            m2.metric("리더 색상", "/".join(analysis.leader_colors) or "미지정")
            m3.metric("2000카운터 / 브릭", f"{analysis.counter_2000_count}장 · {analysis.counter_0_count}장")
            m4.metric("규정 위반", f"{len(analysis.legality_violations)}건")

            if analysis.legality_violations:
                st.error(
                    "\n".join(f"- {v}" for v in analysis.legality_violations),
                    title="덱 색상 · 금제 · 4장 제한 위반 감지",
                    icon=":material/gavel:",
                )
            elif analysis.main_count > 0:
                st.success(
                    "인식된 카드 기준 리더 색상 일치 · 4장 제한 · 금제 규정을 모두 통과했습니다.",
                    title="원피스 덱 규정 통과",
                    icon=":material/verified:",
                )

            if analysis.size_warnings:
                st.warning("\n".join(f"- {w}" for w in analysis.size_warnings), title="덱 매수 규정 안내")

            c1, c2 = st.columns(2)
            with c1:
                curve_df = pd.DataFrame(
                    [{"코스트": k, "매수": v} for k, v in analysis.cost_curve.items()]
                )
                st.echarts_chart(
                    {
                        "tooltip": {"trigger": "axis"},
                        "dataset": {"source": curve_df},
                        "xAxis": {"type": "category", "name": "코스트"},
                        "yAxis": {"type": "value", "name": "장"},
                        "series": [{"type": "bar", "name": "매수", "encode": {"x": "코스트", "y": "매수"}}],
                    },
                    height=275,
                    key="op_cost_curve_chart",
                    alt="원피스 50장 메인 덱의 코스트별 카드 매수 분포 막대 차트",
                )

            with c2:
                counter_df = pd.DataFrame(
                    [
                        {"카운터": "+2000 카운터", "매수": analysis.counter_2000_count},
                        {"카운터": "+1000 카운터", "매수": analysis.counter_1000_count},
                        {"카운터": "0 (카운터리스/브릭)", "매수": analysis.counter_0_count},
                    ]
                )
                st.echarts_chart(
                    {
                        "tooltip": {"trigger": "axis"},
                        "dataset": {"source": counter_df},
                        "xAxis": {"type": "category"},
                        "yAxis": {"type": "value", "name": "장"},
                        "series": [{"type": "bar", "name": "매수", "encode": {"x": "카운터", "y": "매수"}}],
                    },
                    height=275,
                    key="op_counter_chart",
                    alt="메인 덱의 +2000 카운터, +1000 카운터, 카운터리스(0) 분포 막대 차트",
                )

            with st.container(border=True):
                st.markdown("**초기하분포 5장 첫 패 확률 시뮬레이터**")
                sc1, sc2, sc3, sc4 = st.columns(4)
                sim_search = sc1.number_input("1코 서처 수", min_value=0, max_value=20, value=4, key="op_sim_search")
                sim_2k = sc2.number_input(
                    "2000카운터 수",
                    min_value=0,
                    max_value=24,
                    value=min(24, max(0, analysis.counter_2000_count or 12)),
                    key="op_sim_2k",
                )
                sim_early = sc3.number_input("초반 전개(≤3코)", min_value=0, max_value=35, value=20, key="op_sim_early")
                sim_bricks = sc4.number_input(
                    "브릭(0카운터) 수",
                    min_value=0,
                    max_value=30,
                    value=min(30, max(0, analysis.counter_0_count or 14)),
                    key="op_sim_bricks",
                )
                o5 = compute_onepiece_opening_hand_metrics(50, int(sim_search), int(sim_2k), int(sim_bricks), int(sim_early))
                prob_df = pd.DataFrame(
                    [
                        {"지표": "서처 1장+", "첫 패 5장(%)": round(o5["searcher_1plus"] * 100, 1)},
                        {"지표": "2000카운터 1장+", "첫 패 5장(%)": round(o5["counter_2000_1plus"] * 100, 1)},
                        {"지표": "초반 전개 1장+", "첫 패 5장(%)": round(o5["early_play_1plus"] * 100, 1)},
                        {"지표": "브릭 3장+ 위험", "첫 패 5장(%)": round(o5["brick_3plus_risk"] * 100, 1)},
                    ]
                )
                st.echarts_chart(
                    {
                        "tooltip": {"trigger": "axis", "valueFormatter": "%.1f%%"},
                        "dataset": {"source": prob_df},
                        "xAxis": {"type": "category"},
                        "yAxis": {"type": "value", "max": 100, "name": "%"},
                        "series": [{"type": "bar", "name": "첫 패 5장(%)", "encode": {"x": "지표", "y": "첫 패 5장(%)"}}],
                    },
                    height=220,
                    key="op_prob_chart",
                    alt="원피스 첫 패 5장의 서처, 2000카운터, 초반 전개 및 브릭 몰림 확률 차트",
                )

            if analysis.cards:
                cards_df = pd.DataFrame(
                    [
                        {
                            "구분": r.section.upper(),
                            "코드": r.card_id or "-",
                            "카드명": r.display_name,
                            "유형": r.card_type,
                            "색상": "/".join(r.colors) or "-",
                            "코스트": r.cost,
                            "파워": r.power,
                            "카운터": f"+{r.counter}" if r.counter else "0",
                            "매수": r.count,
                            "위반": r.violation,
                        }
                        for r in analysis.cards
                    ]
                )
                st.dataframe(
                    cards_df,
                    width="stretch",
                    hide_index=True,
                    column_config={"위반": st.column_config.CheckboxColumn("위반")},
                    alt="파싱된 원피스 덱리스트 카드별 코드, 색상, 코스트, 파워, 카운터, 위반 여부 테이블",
                )

                if st.button(
                    "이 원피스 덱을 AI 코치에게 진단받기",
                    icon=":material/chat:",
                    type="primary",
                    key="op_deck_send_to_coach",
                ):
                    st.session_state.pending_chat_prompt = build_onepiece_deck_coach_prompt(analysis)
                    st.switch_page("app_pages/chat.py")

    if tab_battle.open:
        with tab_battle:
            st.subheader("배틀 4단계 · 카운터 · DON!!(+1000) 시뮬레이터", icon=":material/account_tree:")
            chosen_preset = st.pills(
                "대표 배틀 시나리오 프리셋",
                list(ONEPIECE_BATTLE_PRESETS.keys()),
                key="op_battle_preset_pills",
            )
            if chosen_preset and st.session_state.get("last_op_battle_preset") != chosen_preset:
                st.session_state.last_op_battle_preset = chosen_preset
                for k, v in ONEPIECE_BATTLE_PRESETS[chosen_preset].items():
                    st.session_state[f"op_b_{k}"] = v
                st.rerun()

            b_c1, b_c2 = st.columns(2)
            with b_c1:
                with st.container(border=True):
                    st.markdown("**공격 측 (자신의 턴)**")
                    atk_name = st.text_input("공격 카드명", key="op_b_attacker_name")
                    a1, a2, a3 = st.columns(3)
                    atk_base = a1.number_input("기본 파워", min_value=0, max_value=20000, step=1000, key="op_b_attacker_base_power")
                    atk_don = a2.number_input("부여 DON!!", min_value=0, max_value=10, step=1, key="op_b_attacker_don")
                    atk_bonus = a3.number_input("효과 보너스", min_value=-5000, max_value=10000, step=1000, key="op_b_attacker_effect_bonus")
                    t1, t2, t3 = st.columns(3)
                    is_turn1 = t1.checkbox("1턴째 어택", key="op_b_is_turn1")
                    has_da = t2.checkbox("더블 어택", key="op_b_has_double_attack")
                    has_ban = t3.checkbox("배니시", key="op_b_has_banish")

            with b_c2:
                with st.container(border=True):
                    st.markdown("**방어 측 (상대 턴)**")
                    def_name = st.text_input("방어 카드명", key="op_b_defender_name")
                    d1, d2, d3 = st.columns(3)
                    def_base = d1.number_input("기본 파워", min_value=0, max_value=20000, step=1000, key="op_b_defender_base_power")
                    def_don = d2.number_input("부여 DON!! (상대턴)", min_value=0, max_value=10, step=1, key="op_b_defender_don")
                    def_is_leader = d3.checkbox("리더 대상", key="op_b_defender_is_leader")

                    used_blk = st.checkbox("블로커 사용", key="op_b_used_blocker")
                    blk_col1, blk_col2 = st.columns(2)
                    blk_name = blk_col1.text_input("블로커 이름", key="op_b_blocker_name", disabled=not used_blk)
                    blk_pow = blk_col2.number_input("블로커 파워", min_value=0, max_value=15000, step=1000, key="op_b_blocker_power", disabled=not used_blk)

                    k1, k2, k3 = st.columns(3)
                    c2k = k1.number_input("+2000 카운터(장)", min_value=0, max_value=10, step=1, key="op_b_counter_2000_cards")
                    c1k = k2.number_input("+1000 카운터(장)", min_value=0, max_value=10, step=1, key="op_b_counter_1000_cards")
                    ev_bonus = k3.number_input("이벤트 카운터(+)", min_value=0, max_value=10000, step=1000, key="op_b_event_counter_bonus")

            sim = simulate_onepiece_battle(
                attacker_name=atk_name,
                attacker_base_power=int(atk_base),
                attacker_don=int(atk_don),
                attacker_effect_bonus=int(atk_bonus),
                defender_name=def_name,
                defender_base_power=int(def_base),
                defender_don=int(def_don),
                defender_is_leader=bool(def_is_leader),
                used_blocker=bool(used_blk),
                blocker_name=blk_name,
                blocker_power=int(blk_pow),
                counter_2000_cards=int(c2k),
                counter_1000_cards=int(c1k),
                event_counter_bonus=int(ev_bonus),
                is_turn1=bool(is_turn1),
                has_double_attack=bool(has_da),
                has_banish=bool(has_ban),
            )

            rm1, rm2, rm3 = st.columns(3)
            rm1.metric("최종 공격 파워", f"{sim.attacker_total_power:,}")
            rm2.metric("최종 방어 파워", f"{sim.defender_total_power:,}")
            rm3.metric(
                "배틀 판정",
                "어택 성공 (공격 ≥ 방어)" if sim.attack_succeeds else "방어 성공",
                delta=(f"막으려면 +{sim.needed_extra_counter:,} 필요" if sim.attack_succeeds else "방어 완료"),
                delta_color="off",
            )

            if not sim.is_valid:
                st.error("\n".join(f"- {e}" for e in sim.errors), title="불법 배틀 선언 감지", icon=":material/error:")
            if sim.warnings:
                st.warning("\n".join(f"- {w}" for w in sim.warnings), title="원피스 배틀 · DON!! 공식 룰 주의")

            viz1, viz2 = st.columns([3, 2], vertical_alignment="top")
            with viz1:
                st.markdown("**배틀 4단계 처리 흐름도**")
                st.mermaid_chart(
                    sanitize_mermaid_for_streamlit(sim.mermaid_diagram),
                    alt="원피스 카드게임 어택, 블록, 카운터, 데미지 스텝 진행 흐름도",
                )
            with viz2:
                st.markdown("**선공 vs 후공 DON!! & 드로우 커브 (1~6턴)**")
                turn_order = st.segmented_control(
                    "턴 순서",
                    options=["선공 (1·3·5·7·9·10)", "후공 (2·4·6·8·10·10)"],
                    default="선공 (1·3·5·7·9·10)",
                    key="op_don_order_ctrl",
                    width="stretch",
                )
                don_rows = get_don_turn_schedule(going_first=(not str(turn_order).startswith("후공")))
                st.dataframe(
                    pd.DataFrame(don_rows),
                    width="stretch",
                    hide_index=True,
                    alt="원피스 카드게임 선공 및 후공 1턴부터 6턴까지의 가용 DON!! 수와 드로우 매수 표",
                )

            if st.button(
                "이 배틀 상황을 AI 룰 코치에게 판정받기",
                icon=":material/chat:",
                type="primary",
                key="op_battle_send_to_coach",
            ):
                st.session_state.pending_chat_prompt = build_onepiece_battle_ruling_prompt(sim)
                st.switch_page("app_pages/chat.py")


if game_id == "mtg":
    _render_mtg_tools()
elif game_id == "pokemon":
    _render_pokemon_tools()
elif game_id == "onepiece":
    _render_onepiece_tools()
else:
    _render_yugioh_tools()
