from __future__ import annotations

import streamlit as st

from src.observability.logging_config import configure_logging
from src.ui.runtime import get_app_settings
from src.ui.sidebar import init_session_state, render_sidebar

st.set_page_config(
    page_icon=":material/playing_cards:",
    layout="wide",
)

settings = get_app_settings()
configure_logging(settings.log_level)
init_session_state(settings)

st.session_state["app_settings"] = settings
st.session_state["runtime_cfg"] = render_sidebar(settings)

page = st.navigation(
    [
        st.Page(
            "app_pages/chat.py",
            title="에이전트 채팅",
            icon=":material/chat:",
            help=(
                "선택한 TCG(유희왕 · MTG · 포켓몬 · 원피스)의 덱 시너지, 공식 룰, 최신 메타를 "
                "완전 격리된 LangGraph 멀티툴 에이전트와 멀티턴으로 질의합니다."
            ),
            default=True,
        ),
        st.Page(
            "app_pages/duel_tools.py",
            title="덱 분석 & 룰 툴",
            icon=":material/construction:",
            help=(
                "선택한 게임에 맞춰 유희왕(.ydk/체인), MTG(마나 커브/스택), 포켓몬(60장/멀리건/턴 룰), "
                "또는 원피스(50장/카운터/배틀·DON!!) 도구를 제공합니다."
            ),
        ),
        st.Page(
            "app_pages/knowledge.py",
            title="카드 DB & 아키텍처",
            icon=":material/database:",
            help=(
                "게임별 격리된 카드·재정 데이터를 검색하고, YGOPRODeck/Scryfall/TCGdex/OPTCG 수집 및 "
                "벡터 DB 갱신과 LangGraph 흐름도를 확인합니다."
            ),
        ),
        st.Page(
            "app_pages/benchmark.py",
            title="벤치마크 비교",
            icon=":material/analytics:",
            help=(
                "Stage 1·2·3 파이프라인의 통과율, 검색·답변 적중률, 환각 방지율, "
                "LLM-as-a-Judge 점수를 비교합니다."
            ),
        ),
        st.Page(
            "app_pages/traces.py",
            title="트레이스 & 비용",
            icon=":material/monitoring:",
            help=(
                "로컬 JSONL 실행 로그, 지연시간 분포, 라우팅 비율, 사용자 만족도, "
                "토큰 사용량과 예상 API 비용을 모니터링합니다."
            ),
        ),
    ],
    position="top",
)

page.run()
