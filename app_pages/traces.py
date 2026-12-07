from __future__ import annotations

import pandas as pd
import streamlit as st

from src.config import Settings
from src.ui.runtime import get_app_settings, get_runtime_trace_store


def _format_feedback_label(val: object) -> str:
    if val == 1 or val == 1.0:
        return "👍 도움됨"
    if val == 0 or val == 0.0:
        return "👎 개선 필요"
    return "-"


settings: Settings = st.session_state.get("app_settings") or get_app_settings()
trace_store = get_runtime_trace_store(settings, st.session_state)

st.title("실행 트레이스 & 비용 모니터링", icon=":material/monitoring:")
if settings.byok_only:
    st.caption(
        "공개 BYOK 모드에서는 모든 채팅·데모·벤치마크 실행 기록과 비용이 현재 브라우저 세션 메모리에만 격리 보관됩니다."
    )
else:
    st.caption(
        "LangSmith 연동 유무와 관계없이 모든 채팅·데모·벤치마크 실행 경로, 사용자 피드백, 토큰/예상 비용이 "
        "`data/traces/runs.jsonl`에 기록됩니다."
    )

recent_traces = trace_store.load_recent(limit=200)
if recent_traces:
    trace_df = pd.DataFrame(recent_traces)
    if "game" not in trace_df.columns:
        trace_df["game"] = "yugioh"
    else:
        trace_df["game"] = trace_df["game"].fillna("yugioh")

    with st.container(border=True):
        f0, f1, f2, f3, f4 = st.columns([1.5, 2, 2, 2, 2], vertical_alignment="bottom")
        game_opts = ["전체", *sorted({str(x) for x in trace_df["game"].dropna().unique()})]
        game_filter = f0.segmented_control("게임 필터", options=game_opts, default="전체", key="traces_game_filter")
        source_opts = ["전체", *sorted({str(x) for x in trace_df.get("source", pd.Series(dtype=str)).dropna().unique()})]
        source_filter = f1.segmented_control("실행 소스", options=source_opts, default="전체", key="traces_src_filter")
        stage_opts = sorted({int(x) for x in trace_df.get("stage", pd.Series(dtype=int)).dropna().unique()})
        stage_filter = f2.pills(
            "Stage 필터",
            options=stage_opts,
            selection_mode="multi",
            format_func=lambda s: f"Stage {s}",
            key="traces_stage_filter",
        )
        route_opts = sorted({str(x) for x in trace_df.get("route", pd.Series(dtype=str)).fillna("vectorstore").unique()})
        route_filter = f3.pills("라우트 필터", options=route_opts, selection_mode="multi", key="traces_route_filter")
        with f4:
            only_fallback = st.checkbox("Fallback 실행만 보기", key="traces_only_fb")
            only_negative = st.checkbox("부정 피드백(👎)만 보기", key="traces_only_neg")

    filtered_df = trace_df.copy()
    if game_filter and game_filter != "전체":
        filtered_df = filtered_df[filtered_df["game"] == game_filter]
    if source_filter and source_filter != "전체" and "source" in filtered_df.columns:
        filtered_df = filtered_df[filtered_df["source"] == source_filter]
    if stage_filter and "stage" in filtered_df.columns:
        filtered_df = filtered_df[filtered_df["stage"].isin(stage_filter)]
    if route_filter and "route" in filtered_df.columns:
        filtered_df = filtered_df[filtered_df["route"].fillna("vectorstore").isin(route_filter)]
    if only_fallback and "insufficient_evidence" in filtered_df.columns:
        filtered_df = filtered_df[filtered_df["insufficient_evidence"] == True]  # noqa: E712
    if only_negative and "feedback" in filtered_df.columns:
        filtered_df = filtered_df[filtered_df["feedback"] == 0]
    filtered_df = filtered_df.reset_index(drop=True)

    total_runs = len(filtered_df)
    if total_runs > 0:
        avg_lat = round(float(filtered_df.get("latency_ms", pd.Series([0.0])).fillna(0.0).mean()), 1)
        rewrite_runs = int((filtered_df.get("retry_count", pd.Series([0])).fillna(0).astype(int) > 0).sum())
        fallback_runs = int((filtered_df.get("insufficient_evidence", pd.Series([False])).fillna(False) == True).sum())  # noqa: E712
        total_tokens = int(filtered_df.get("total_tokens", pd.Series([0])).fillna(0).astype(int).sum())
        total_cost = float(filtered_df.get("estimated_cost_usd", pd.Series([0.0])).fillna(0.0).sum())

        if "feedback" in filtered_df.columns:
            rated = filtered_df[filtered_df["feedback"].isin([0, 1, 0.0, 1.0])]
            if len(rated) > 0:
                pos = int((rated["feedback"] == 1).sum())
                sat_str = f"{(pos / len(rated)) * 100:.1f}% ({pos}/{len(rated)})"
            else:
                sat_str = "평가 없음"
        else:
            sat_str = "평가 없음"
    else:
        avg_lat = 0.0
        rewrite_runs = 0
        fallback_runs = 0
        total_tokens = 0
        total_cost = 0.0
        sat_str = "평가 없음"

    r1_c1, r1_c2, r1_c3 = st.columns(3)
    r1_c1.metric("필터된 실행 수", f"{total_runs}건")
    r1_c2.metric("평균 지연시간", f"{avg_lat} ms")
    r1_c3.metric("Rewrite 발동률", f"{(rewrite_runs / max(total_runs, 1)) * 100:.1f}%")

    r2_c1, r2_c2, r2_c3 = st.columns(3)
    r2_c1.metric("안전 종료(Fallback)", f"{fallback_runs}건")
    r2_c2.metric("사용자 만족도 (👍)", sat_str)
    r2_c3.metric("누적 토큰 / 비용", f"{total_tokens:,} tok", delta=f"${total_cost:.5f}", delta_color="off")

    c1, c2 = st.columns(2)
    with c1:
        if not filtered_df.empty and "latency_ms" in filtered_df.columns:
            lat_df = (
                filtered_df.head(20)
                .iloc[::-1]
                .reset_index(drop=True)
                .assign(run_idx=lambda df: [f"#{i + 1}" for i in range(len(df))])
            )
            st.echarts_chart(
                {
                    "tooltip": {"trigger": "axis", "valueFormatter": "%.1f ms"},
                    "dataset": {"source": lat_df[["run_idx", "latency_ms"]]},
                    "xAxis": {"type": "category"},
                    "yAxis": {"type": "value", "name": "ms"},
                    "series": [
                        {
                            "type": "line",
                            "name": "지연시간(ms)",
                            "smooth": True,
                            "encode": {"x": "run_idx", "y": "latency_ms"},
                        }
                    ],
                },
                height=300,
                key="traces_latency_line",
                alt="최근 20건 실행의 응답 지연시간(ms) 추이 선형 차트",
            )

    with c2:
        if not filtered_df.empty and "route" in filtered_df.columns:
            route_counts = (
                filtered_df["route"]
                .fillna("vectorstore")
                .astype(str)
                .value_counts()
                .rename_axis("route")
                .reset_index(name="count")
            )
            st.echarts_chart(
                {
                    "tooltip": {"trigger": "axis"},
                    "dataset": {"source": route_counts},
                    "xAxis": {"type": "category"},
                    "yAxis": {"type": "value", "name": "건수"},
                    "series": [
                        {
                            "type": "bar",
                            "name": "실행 건수",
                            "encode": {"x": "route", "y": "count"},
                        }
                    ],
                },
                height=300,
                key="traces_route_bar",
                alt="Router가 선택한 검색 경로(vectorstore, web_search, hybrid, out_of_domain)별 분포 차트",
            )

    if not filtered_df.empty:
        if "feedback" in filtered_df.columns:
            filtered_df["피드백"] = filtered_df["feedback"].apply(_format_feedback_label)
        else:
            filtered_df["피드백"] = "-"

        display_cols = [
            "timestamp",
            "game",
            "source",
            "stage",
            "route",
            "피드백",
            "retry_count",
            "insufficient_evidence",
            "total_tokens",
            "estimated_cost_usd",
            "latency_ms",
            "execution_path",
            "question",
        ]
        present_cols = [c for c in display_cols if c in filtered_df.columns]
        st.caption("행을 클릭하면 아래에 해당 실행의 최종 재작성 질의·토큰·경로 상세 인스펙터가 표시됩니다.")
        sel_event = st.dataframe(
            filtered_df[present_cols],
            width="stretch",
            hide_index=True,
            on_select="rerun",
            selection_mode="single-row",
            key="traces_log_table",
            alt="로컬 실행 트레이스 로그: 시각, 소스, Stage, 라우트, 피드백, 토큰, 비용, 지연시간, 실행 경로",
        )

        selected_rows = getattr(getattr(sel_event, "selection", None), "rows", []) or []
        if selected_rows:
            row_idx = selected_rows[0]
            if 0 <= row_idx < len(filtered_df):
                row = filtered_df.iloc[row_idx].to_dict()
                with st.container(border=True):
                    st.markdown(f"**실행 상세 인스펙터 (`{row.get('trace_id', '-')}`)**")
                    st.markdown(f"- **원문 질문:** {row.get('question', '')}")
                    st.markdown(f"- **최종 검색 질의:** `{row.get('final_query', row.get('question', ''))}`")
                    st.markdown(
                        f"- **게임 / 소스 / Stage / 라우트:** `{row.get('game', 'yugioh')}` / `{row.get('source', '')}` / "
                        f"`Stage {row.get('stage', '')}` / `{row.get('route', '')}`"
                    )
                    st.markdown(f"- **실행 경로:** `{row.get('execution_path', '')}`")
                    st.markdown(
                        f"- **토큰·비용·지연:** 입력 `{row.get('input_tokens', 0)}` + 출력 `{row.get('output_tokens', 0)}` = "
                        f"`{row.get('total_tokens', 0)}` tok (`${float(row.get('estimated_cost_usd', 0.0) or 0.0):.5f}`) · "
                        f"`{row.get('latency_ms', 0)}ms` · **피드백:** {row.get('피드백', '-')}"
                    )
    else:
        st.info("선택한 필터 조건에 일치하는 실행 기록이 없습니다.", title="검색 결과 없음")

    btn_col1, btn_col2 = st.columns([1, 1])
    with btn_col1:
        jsonl_payload = trace_store.export_jsonl()
        st.download_button(
            "JSONL 로그 다운로드",
            data=jsonl_payload,
            file_name="tcg_agent_runs.jsonl",
            mime="application/x-ndjson",
            icon=":material/download:",
        )
    with btn_col2:
        if st.button("트레이스 로그 비우기", icon=":material/delete:", type="secondary"):
            trace_store.clear()
            st.success("로컬 트레이스 로그를 초기화했습니다.")
            st.rerun()
else:
    st.info(
        "아직 기록된 실행 트레이스가 없습니다. 에이전트 채팅이나 벤치마크를 실행하면 여기에 표시됩니다.",
        title="실행 기록 없음",
        icon=":material/info:",
    )
