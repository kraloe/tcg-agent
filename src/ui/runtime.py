from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Callable

import chromadb
import streamlit as st
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings

from src.config import Settings, load_settings, load_streamlit_secrets
from src.games import get_game_profile
from src.ingestion.chunker import load_and_chunk_all
from src.ingestion.mtg_chunker import load_and_chunk_mtg_all
from src.ingestion.onepiece_chunker import load_and_chunk_onepiece_all
from src.ingestion.pokemon_chunker import load_and_chunk_pokemon_all
from src.observability.tracing import LocalTraceStore, SessionTraceStore
from src.retrieval.hybrid import BM25Index, create_hybrid_retriever
from src.retrieval.vectorstore import (
    create_retriever,
    get_collection_count,
    load_vectorstore,
)


def get_app_settings() -> Settings:
    """Load application settings merging .env, OS environment, and Streamlit secrets."""
    return load_settings(secrets=load_streamlit_secrets())


@st.cache_data(ttl="5m", max_entries=8)
def load_catalog_data(
    raw_dir_str: str,
    game_id: str = "yugioh",
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, int]]:
    """Load merged card catalog (with image_url backfill) and official rulings for UI exploration."""
    raw_dir = Path(raw_dir_str)
    seed_path = raw_dir / "kr_seed_cards_rulings.json"
    if not seed_path.exists():
        return [], [], {"seed_cards": 0, "api_cards_added": 0, "total_cards": 0, "total_rulings": 0}

    with seed_path.open("r", encoding="utf-8") as f:
        seed_data = json.load(f)

    seed_cards = [dict(c) for c in seed_data.get("cards", [])]
    rulings = [dict(r) for r in seed_data.get("rulings", [])]

    by_en = {
        str(c.get("name_en") or "").strip().lower(): c
        for c in seed_cards
        if c.get("name_en")
    }
    seen_en = set(by_en.keys())
    api_added = 0

    clean_game = str(game_id).lower()
    if clean_game == "mtg":
        api_filename = "scryfall_cards.json"
    elif clean_game == "pokemon":
        api_filename = "tcgdex_cards.json"
    elif clean_game == "onepiece":
        api_filename = "optcg_cards.json"
    else:
        api_filename = "ygoprodeck_cards.json"
    api_path = raw_dir / api_filename
    if api_path.exists():
        with api_path.open("r", encoding="utf-8") as f:
            api_data = json.load(f)
        for card in api_data.get("cards", []):
            en_key = str(card.get("name_en") or card.get("name_kr") or card.get("card_id") or "").strip().lower()
            if en_key and en_key in seen_en:
                existing = by_en.get(en_key)
                if existing is not None:
                    for field in (
                        "card_id",
                        "image_url",
                        "archetype",
                        "mana_cost",
                        "hp",
                        "regulation_mark",
                        "legal_standard",
                        "legal_modern",
                        "legal_commander",
                        "legal_expanded",
                        "cost",
                        "power",
                        "counter",
                        "ban_status",
                    ):
                        if not existing.get(field) and card.get(field):
                            existing[field] = card[field]
                continue
            if en_key:
                seen_en.add(en_key)
            seed_cards.append(dict(card))
            api_added += 1

    stats = {
        "seed_cards": len(seed_data.get("cards", [])),
        "api_cards_added": api_added,
        "total_cards": len(seed_cards),
        "total_rulings": len(rulings),
    }
    return seed_cards, rulings, stats


@st.cache_data(ttl="5m", max_entries=8)
def load_cached_documents(raw_dir_str: str, game_id: str = "yugioh") -> list[Document]:
    """Load and semantically chunk all card and ruling documents for `game_id` (cached)."""
    raw_dir = Path(raw_dir_str)
    if not (raw_dir / "kr_seed_cards_rulings.json").exists():
        return []
    clean_game = str(game_id).lower()
    if clean_game == "mtg":
        docs, _ = load_and_chunk_mtg_all(raw_dir)
    elif clean_game == "pokemon":
        docs, _ = load_and_chunk_pokemon_all(raw_dir)
    elif clean_game == "onepiece":
        docs, _ = load_and_chunk_onepiece_all(raw_dir)
    else:
        docs, _ = load_and_chunk_all(raw_dir)
    return docs


@st.cache_resource(max_entries=8)
def get_cached_bm25_index(raw_dir_str: str, doc_count: int, game_id: str = "yugioh") -> BM25Index:
    """Build and cache the Korean/English BM25Index keyed by directory, count, and game."""
    _ = doc_count
    docs = load_cached_documents(raw_dir_str, game_id=game_id)
    return BM25Index(docs)


@st.cache_data(ttl="5m", max_entries=8)
def load_cached_benchmark_cases(path_str: str) -> list[dict[str, Any]]:
    """Load benchmark evaluation cases from JSON (cached)."""
    path = Path(path_str)
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_resource(max_entries=4)
def get_cached_chroma_client(persist_dir_str: str):
    """Cache the persistent Chroma client without holding user API credentials."""
    return chromadb.PersistentClient(path=persist_dir_str)


def create_session_vectorstore(
    persist_dir: Path,
    api_key: str,
    embedding_model: str,
    collection_name: str,
):
    """Bind the cached Chroma client to the current user's ephemeral OpenAIEmbeddings."""
    client = get_cached_chroma_client(str(persist_dir))
    embeddings = OpenAIEmbeddings(api_key=api_key, model=embedding_model)
    return Chroma(
        client=client,
        collection_name=collection_name,
        embedding_function=embeddings,
    )


@st.cache_resource(max_entries=4)
def get_cached_vectorstore(
    persist_dir_str: str,
    api_key: str,
    embedding_model: str,
    collection_name: str,
):
    """Cache the ChromaDB vector store instance across Streamlit reruns."""
    return load_vectorstore(
        persist_dir=Path(persist_dir_str),
        api_key=api_key,
        embedding_model=embedding_model,
        collection_name=collection_name,
    )


def get_runtime_trace_store(
    settings: Settings,
    session_state: Any,
) -> LocalTraceStore | SessionTraceStore:
    """Return an isolated per-session trace store in public BYOK mode, or local JSONL store."""
    if settings.byok_only:
        records = session_state.setdefault("session_traces", [])
        return SessionTraceStore(records)
    return LocalTraceStore(settings.trace_log_path)


def clear_runtime_caches() -> None:
    """Clear cached catalog, documents, BM25 index, and Chroma handles after index updates."""
    load_catalog_data.clear()
    load_cached_documents.clear()
    get_cached_bm25_index.clear()
    get_cached_chroma_client.clear()
    get_cached_vectorstore.clear()


def build_runtime_retriever(
    settings: Settings,
    api_key: str,
    k: int,
    use_hybrid: bool = True,
    game_id: str = "yugioh",
) -> tuple[Callable[[str, dict[str, Any] | None], list[Document]], int]:
    """Build the runtime vector or BM25+Vector hybrid retriever isolated to `game_id`."""
    profile = get_game_profile(game_id)
    raw_dir = profile.resolve_raw_dir(settings)
    collection_name = profile.resolve_collection_name(settings)

    current_chunks = get_collection_count(settings.chroma_persist_dir, collection_name)
    vector_fn = None
    if current_chunks > 0 and api_key.strip():
        vectorstore = create_session_vectorstore(
            persist_dir=settings.chroma_persist_dir,
            api_key=api_key.strip(),
            embedding_model=settings.embedding_model,
            collection_name=collection_name,
        )
        vector_fn = create_retriever(vectorstore, k=k)

    if use_hybrid:
        docs = load_cached_documents(str(raw_dir), game_id=profile.game_id)
        if docs:
            bm25_idx = get_cached_bm25_index(str(raw_dir), len(docs), game_id=profile.game_id)
            hybrid_fn = create_hybrid_retriever(
                vector_retriever_fn=vector_fn,
                documents=docs,
                k=k,
                vector_weight=settings.vector_weight,
                bm25_weight=settings.bm25_weight,
                bm25_index=bm25_idx,
            )
            return hybrid_fn, current_chunks

    if vector_fn is not None:
        return vector_fn, current_chunks
    return (lambda _q, _f=None: []), current_chunks


def build_dynamic_followups(
    docs: list[dict[str, Any]],
    route: str = "vectorstore",
    actual_fallback: bool = False,
    game_id: str = "yugioh",
) -> dict[str, str]:
    """Generate context-aware follow-up suggestion chips from retrieved evidence cards."""
    if actual_fallback:
        return {}

    card_names: list[str] = []
    seen: set[str] = set()
    for doc in docs:
        if doc.get("source_type") in ("card", "api_live"):
            title = str(doc.get("title") or "").strip()
            if title and title not in seen:
                seen.add(title)
                card_names.append(title)
        if len(card_names) >= 2:
            break

    if str(game_id).lower() == "mtg":
        if len(card_names) >= 2:
            c1, c2 = card_names[0], card_names[1]
            return {
                f"{c1} 대체 카드": f"{c1} 대신 채용할 수 있는 대체 카드와 마나 효율을 비교해줘",
                f"{c1}·{c2} 스택 룰": f"{c1}와 {c2}가 같은 스택에서 얽힐 때 우선권과 LIFO 판정 주의점을 알려줘",
                "포맷 적법성 정리": f"{c1}, {c2}의 Standard/Modern/Commander 적법성과 활용 포맷을 정리해줘",
            }
        if len(card_names) == 1:
            c1 = card_names[0]
            return {
                f"{c1} 시너지 카드": f"{c1}와 시너지가 좋은 핵심 카드 조합을 추천해줘",
                f"{c1} 스택·SBA 판정": f"{c1} 발동 및 해결 시 스택·대상 상실·SBA 주의점을 알려줘",
                f"{c1} 최신 메타 채용": f"최근 MTG 모던·커맨더 메타에서 {c1} 채용 추세를 알려줘",
            }
        if route == "web_search":
            return {
                "상위 티어 약점·사이드": "방금 언급된 MTG 상위 티어 덱을 상대로 효과적인 사이드보드 카드를 추천해줘",
                "B&R 금제 영향": "최근 MTG B&R 금제 개정이 포맷 메타에 미친 영향을 정리해줘",
                "핵심 스택 판정": "현재 메타 핵심 카드들의 실전 스택·우선권 판정 주의점을 알려줘",
            }
        return {
            "대체 카드 추천": "방금 설명한 핵심 카드 대신 채용할 수 있는 대체 카드를 추천해줘",
            "스택 판정 주의점": "방금 언급한 카드들을 실전 스택에서 발동할 때 주의할 룰 포인트를 알려줘",
            "포맷 적법성 확인": "방금 다룬 카드들의 Standard/Modern/Commander 적법성을 정리해줘",
        }

    if str(game_id).lower() == "pokemon":
        if len(card_names) >= 2:
            c1, c2 = card_names[0], card_names[1]
            return {
                f"{c1} 대체 카드": f"{c1} 대신 채용할 수 있는 대체 카드와 스탠다드 장단점을 비교해줘",
                f"{c1}·{c2} 실전 룰": f"{c1}와 {c2}가 함께 쓰일 때 진화·특성·선공 1턴 주의점을 알려줘",
                "레귤레이션 & 로테이션": f"{c1}, {c2}의 레귤레이션 마크와 스탠다드 로테이션 영향을 정리해줘",
            }
        if len(card_names) == 1:
            c1 = card_names[0]
            return {
                f"{c1} 시너지 카드": f"{c1}와 시너지가 좋은 파트너 포켓몬·트레이너스 조합을 추천해줘",
                f"{c1} 데미지·특성 룰": f"{c1}의 특성 타이밍·테라스탈·약점 판정 주의점을 알려줘",
                f"{c1} 최신 스탠다드 채용": f"최근 포켓몬 TCG 스탠다드 메타에서 {c1} 채용 추세를 알려줘",
            }
        if route == "web_search":
            return {
                "상위 티어 카운터": "방금 언급된 스탠다드 상위 티어 덱을 상대로 효과적인 견제 카드를 추천해줘",
                "로테이션 영향": "최근 포켓몬 TCG 레귤레이션 로테이션이 메타에 미친 영향을 정리해줘",
                "테라스탈·ACE SPEC 룰": "현재 메타 핵심 카드들의 실전 룰 판정 주의점을 알려줘",
            }
        return {
            "대체 카드 추천": "방금 설명한 핵심 카드 대신 채용할 수 있는 대체 카드를 추천해줘",
            "실전 룰 주의점": "방금 언급한 카드들을 실전에서 사용할 때 주의할 룰 포인트를 알려줘",
            "레귤레이션 확인": "방금 다룬 카드들의 스탠다드 레귤레이션 마크를 정리해줘",
        }

    if str(game_id).lower() == "onepiece":
        if len(card_names) >= 2:
            c1, c2 = card_names[0], card_names[1]
            return {
                f"{c1} 대체 카드": f"{c1} 대신 채용할 수 있는 동일 색상 대체 카드와 카운터 수치를 비교해줘",
                f"{c1}·{c2} 배틀/효과 룰": f"{c1}와 {c2}가 함께 필드에 있을 때 돈!! 부여와 어택/효과 처리 순서를 알려줘",
                "리더 시너지 & 브릭 관리": f"{c1}, {c2} 채용 시 2000카운터와 브릭 비율 균형을 어떻게 맞추면 좋을까?",
            }
        if len(card_names) == 1:
            c1 = card_names[0]
            return {
                f"{c1} 시너지 카드": f"{c1}와 시너지가 좋은 리더 및 캐릭터 조합을 추천해줘",
                f"{c1} 배틀/트리거 룰": f"{c1}의 속공·블로커·트리거 처리 주의점을 알려줘",
                f"{c1} 최신 메타 채용": f"최근 원피스 카드게임 메타에서 {c1} 채용 추세를 알려줘",
            }
        if route == "web_search":
            return {
                "상위 티어 카운터": "방금 언급된 원피스 상위 티어 리더를 상대로 효과적인 견제 카드를 추천해줘",
                "금제 영향": "최근 원피스 카드게임 금지·제한 변동이 메타에 미친 영향을 정리해줘",
                "배틀·DON!! 룰 포인트": "현재 메타 핵심 카드들의 실전 배틀/DON!! 판정 주의점을 알려줘",
            }
        return {
            "대체 카드 추천": "방금 설명한 핵심 카드 대신 채용할 수 있는 대체 카드를 추천해줘",
            "배틀·카운터 주의점": "방금 언급한 카드들의 배틀 스텝 및 카운터 룰 주의점을 알려줘",
            "금제·리더 색상 확인": "방금 다룬 카드들의 금제 상태와 리더 색상 시너지를 정리해줘",
        }

    if len(card_names) >= 2:
        c1, c2 = card_names[0], card_names[1]
        return {
            f"{c1} 대체 카드": f"{c1} 대신 채용할 수 있는 대체 카드와 장단점을 비교해줘",
            f"{c1}·{c2} 체인 재정": f"{c1}와 {c2}가 같은 체인에서 얽힐 때 실전 체인 처리 주의점을 알려줘",
            "OCG/TCG 금제 정리": f"{c1}, {c2}의 현재 OCG/TCG 금제 상태와 덱 투입 매수를 정리해줘",
        }
    if len(card_names) == 1:
        c1 = card_names[0]
        return {
            f"{c1} 시너지 카드": f"{c1}와 시너지가 좋은 핵심 카드 조합을 추천해줘",
            f"{c1} 체인 판정": f"{c1} 발동 시 체인/타이밍·무효 판정 주의점을 알려줘",
            f"{c1} 최신 메타 채용": f"최근 유희왕 OCG 메타에서 {c1} 채용 추세와 금제 현황 알려줘",
        }
    if route == "web_search":
        return {
            "상위 티어 약점·카운터": "방금 언급된 OCG 상위 티어 덱을 상대로 효과적인 패트랩과 사이드 카드를 추천해줘",
            "금제 핵심 영향": "최근 OCG 금제 개정이 주요 티어 덱 전개에 미친 영향을 정리해줘",
            "체인 판정 포인트": "현재 메타 핵심 카드들의 실전 체인 판정 주의점을 알려줘",
        }
    return {
        "대체 카드 추천": "방금 설명한 핵심 카드 대신 채용할 수 있는 대체 카드를 추천해줘",
        "체인 판정 주의점": "방금 언급한 카드들을 실전 체인에서 발동할 때 주의할 재정 포인트를 알려줘",
        "금제 영향 확인": "방금 다룬 카드들의 현재 OCG/TCG 금제 상태를 정리해줘",
    }


def format_chat_as_markdown(
    messages: list[dict[str, Any]],
    game_title: str = "유희왕 TCG AI 코치",
) -> str:
    """Export a conversation history list into a clean downloadable Markdown report."""
    lines: list[str] = [f"# {game_title} 대화 리포트", ""]
    for msg in messages:
        role = msg.get("role", "user")
        content = str(msg.get("content") or "").strip()
        if role == "user":
            lines.append(f"## 사용자 질문\n\n{content}\n")
        else:
            lines.append(f"## AI 코치 답변\n\n{content}\n")
            if msg.get("path_summary"):
                lines.append(f"> {msg['path_summary']}\n")
            docs = msg.get("docs") or []
            if docs:
                lines.append("**인용 근거 목록:**")
                for idx, doc in enumerate(docs, start=1):
                    src = doc.get("source_type", "")
                    title = doc.get("title", "문서")
                    lines.append(f"- [{idx}] {title} (`{src}`)")
                lines.append("")
        lines.append("---\n")
    return "\n".join(lines)


def format_banlist_badge(status: str) -> str:
    """Format an OCG/TCG banlist status as an accessible color+text Streamlit badge directive."""
    clean = (status or "Unlimited").strip()
    lower = clean.lower()
    if lower == "forbidden":
        return f":red-badge[{clean}]"
    if lower == "limited":
        return f":orange-badge[{clean}]"
    if lower == "semi-limited":
        return f":yellow-badge[{clean}]"
    return f":green-badge[{clean}]"


def format_legality_badge(status: str) -> str:
    """Format an MTG format legality status as an accessible color+text Streamlit badge directive."""
    clean = (status or "not_legal").strip()
    lower = clean.lower()
    if lower == "banned":
        return f":red-badge[{clean}]"
    if lower == "restricted":
        return f":orange-badge[{clean}]"
    if lower == "legal":
        return f":green-badge[{clean}]"
    return f":gray-badge[{clean}]"


def sanitize_mermaid_for_streamlit(diagram: str) -> str:
    """Strip optional YAML frontmatter from LangGraph Mermaid strings if present."""
    stripped = diagram.strip()
    if stripped.startswith("---"):
        match = re.match(r"^---\s*\n.*?\n---\s*\n", stripped, flags=re.DOTALL)
        if match:
            return stripped[match.end() :].strip()
    return stripped


def serialize_documents(docs: list[Document]) -> list[dict[str, Any]]:
    """Convert retrieved LangChain Documents into serializable UI evidence dictionaries."""
    items: list[dict[str, Any]] = []
    for doc in docs:
        meta = doc.metadata or {}
        items.append(
            {
                "game": meta.get("game", "yugioh"),
                "title": meta.get("card_name") or meta.get("title") or "문서",
                "card_name_en": meta.get("card_name_en", ""),
                "source_type": meta.get("source_type", "unknown"),
                "chunk_type": meta.get("chunk_type", ""),
                "ban_ocg": meta.get("ban_ocg", ""),
                "ban_tcg": meta.get("ban_tcg", ""),
                "mana_cost": meta.get("mana_cost", ""),
                "cmc": meta.get("cmc"),
                "legal_standard": meta.get("legal_standard", ""),
                "legal_modern": meta.get("legal_modern", ""),
                "legal_commander": meta.get("legal_commander", ""),
                "legal_expanded": meta.get("legal_expanded", ""),
                "hp": meta.get("hp", 0),
                "supertype": meta.get("supertype", ""),
                "subtypes": meta.get("subtypes", ""),
                "regulation_mark": meta.get("regulation_mark", ""),
                "card_id": meta.get("card_id", ""),
                "colors": meta.get("colors", ""),
                "cost": meta.get("cost", 0),
                "power": meta.get("power", 0),
                "counter": meta.get("counter", 0),
                "ban_status": meta.get("ban_status", ""),
                "image_url": meta.get("image_url", ""),
                "url": meta.get("url", ""),
                "rrf_score": meta.get("rrf_score"),
                "content": doc.page_content,
            }
        )
    return items


def step_to_timeline_item(
    node_name: str,
    node_output: dict[str, Any],
    latest_step: dict[str, Any],
    max_retries: int,
    live_api_label: str = "YGOPRODeck",
) -> tuple[str, str]:
    """Convert a LangGraph node update into a `(label, detail_markdown)` step timeline entry."""
    if node_name == "route_query":
        route = node_output.get("route", "vectorstore")
        reason = node_output.get("route_reason", "")
        search_q = node_output.get("question", "")
        return (
            f"질의 라우팅 (`{route}`)",
            f"**선택 사유:** {reason}\n\n**검색 질의:** `{search_q}`",
        )
    if node_name == "retrieve":
        docs = node_output.get("documents", [])
        attempt = latest_step.get("attempt", 1)
        q = latest_step.get("query", "")
        live_cnt = int(latest_step.get("live_api_count", 0) or 0)
        live_note = f" · {live_api_label} 실시간 +{live_cnt}건" if live_cnt > 0 else ""
        sources = ", ".join(latest_step.get("top_sources") or []) or "없음"
        return (
            f"지식 DB 검색 #{attempt} ({len(docs)}건{live_note})",
            f"**질의:** `{q}`\n\n**상위 근거:** {sources}",
        )
    if node_name == "web_search":
        docs = node_output.get("documents", [])
        attempt = latest_step.get("attempt", 1)
        q = latest_step.get("query", "")
        sources = ", ".join(latest_step.get("top_sources") or []) or "없음"
        return (
            f"실시간 웹 메타 검색 #{attempt} ({len(docs)}건)",
            f"**질의:** `{q}`\n\n**수집 출처:** {sources}",
        )
    if node_name == "hybrid_retrieve":
        attempt = latest_step.get("attempt", 1)
        q = latest_step.get("query", "")
        vec_cnt = latest_step.get("vector_count", 0)
        web_cnt = latest_step.get("web_count", 0)
        live_cnt = int(latest_step.get("live_api_count", 0) or 0)
        live_note = f" + 실시간 API {live_cnt}건" if live_cnt > 0 else ""
        return (
            f"병렬 하이브리드 검색 #{attempt} (DB {vec_cnt}건 + 웹 {web_cnt}건{live_note})",
            f"**질의:** `{q}`",
        )
    if node_name == "grade_documents":
        grade = node_output.get("grade_result", "no")
        reason = node_output.get("grade_reason", "")
        rel_cnt = latest_step.get("relevant_count", 0)
        total_cnt = latest_step.get("total_docs", 0)
        verdict = "충분 (pass)" if grade == "yes" else "보강 필요 (fail)"
        detail = f"**판정 결과:** {verdict} — 유효 근거 `{rel_cnt}/{total_cnt}`건\n\n**사유:** {reason}"
        missing = node_output.get("missing_aspects")
        if missing:
            detail += f"\n\n**부족한 관점:** {missing}"
        return f"근거 충분성 검증 ({grade})", detail
    if node_name == "rewrite":
        retry_cnt = node_output.get("retry_count", latest_step.get("retry_count", 1))
        from_q = latest_step.get("from_query", "")
        to_q = node_output.get("question", latest_step.get("to_query", ""))
        terms = latest_step.get("replaced_terms") or []
        term_line = f"\n\n**치환 용어:** {', '.join(terms)}" if terms else ""
        return (
            f"공식 용어 질의 재작성 ({retry_cnt}/{max_retries})",
            f"`{from_q}` → **`{to_q}`**{term_line}",
        )
    if node_name == "generate":
        doc_cnt = latest_step.get("doc_count", 0)
        return (
            f"시너지 & 룰 리포트 작성 (근거 {doc_cnt}건)",
            "검증된 근거 문서를 인용하여 최종 답변을 생성했습니다.",
        )
    if node_name == "fallback":
        fast_exit = latest_step.get("fast_exit", False)
        reason = latest_step.get("reason", "")
        mode_note = "도메인 외 조기 차단" if fast_exit else "재검색 상한 도달 안전 종료"
        return (
            f"안전 종료 ({mode_note})",
            f"**종료 사유:** {reason}",
        )
    return node_name, json.dumps(latest_step, ensure_ascii=False)
