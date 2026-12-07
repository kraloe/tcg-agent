from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING, Any, Callable, Literal, TypeVar

from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from src.graph.glossary import format_cross_lingual_hints, format_glossary_for_prompt
from src.graph.state import TCGState

if TYPE_CHECKING:
    from src.games.base import GameProfile

RetrieverFn = Callable[..., list[Document]]
WebSearchFn = Callable[[str], list[Document]]
CardLookupFn = Callable[[str], list[Document]]
SchemaT = TypeVar("SchemaT", bound=BaseModel)

SYSTEM_PROMPT = """당신은 유희왕 OCG/TCG 전문 덱 빌딩 및 공식 룰 판정 코치입니다.
반드시 아래 제공된 [검색된 카드·재정 근거]만을 바탕으로 답변하세요.
근거 문서에 없는 카드 효과, 금제 정보, 재정 규칙을 지어내지 말고, 근거가 부족할 경우 부족한 부분을 솔직하게 명시하세요.
근거를 인용할 때는 본문에서 `[1]`, `[2]`처럼 문서 번호를 인라인으로 표기하세요.
웹 검색(`source_type="web"`) 결과가 포함된 경우 최신 대회/메타 동향을 설명할 때 출처 제목이나 URL을 함께 인용하세요.

출력 형식은 반드시 다음 3개 섹션을 포함하세요:
### 1. 한줄 시너지 요약
- 질문 의도에 맞춘 핵심 결론을 1문장으로 요약합니다.

### 2. 추천 카드 & 시너지 분석
- 검색된 카드 텍스트(발동 조건, 코스트, 효과), 금제 현황(OCG/TCG), 또는 최신 메타 동향을 근거로 시너지 및 채용 포인트를 설명합니다.

### 3. 재정 및 룰 판정 근거
- 검색된 공식 룰북/Q&A, 카드 텍스트, 또는 웹 출처를 인용하여 체인/발동/무효 판정 시 주의점을 설명합니다.
- 만약 질문에 사용된 은어나 키워드 때문에 관련 근거가 충분히 검색되지 않았다면, 어떤 부분이 부족한지 명확히 안내하세요.
"""

ROUTER_SYSTEM_PROMPT = """당신은 유희왕 TCG/OCG 에이전트의 검색 도구 라우터(Router)입니다.
사용자 질문의 의도를 분석해 가장 적합한 검색 경로를 1개 선택하세요.

선택지:
1. "vectorstore": 개별 카드의 정확한 텍스트·효과·코스트·시너지 추천, 또는 공식 룰북·체인·발동·무효 재정 판정을 묻는 질문.
2. "web_search": 최신 연도/시즌 대회 입상 덱, 최신 티어표, 최근 금제 개정 소식, 신팩/메타 환경 동향을 묻는 질문.
3. "hybrid": 최신 대회 메타/채용 추세와 카드 효과 시너지 또는 공식 재정 판정을 함께 묻는 복합 질문.
4. "out_of_domain": 포켓몬 카드, 매직 더 개더링(MTG), 하스스톤 등 타 카드게임 질문이나 유희왕 OCG/TCG와 명백히 무관한 잡담/일반 질의. 불필요한 검색 및 재작성 비용을 막기 위해 즉시 안전 종료합니다.

규칙:
- 유희왕 카드/덱/재정 질문이 불명확하더라도 유희왕 맥락이라면 "vectorstore", "web_search", "hybrid" 중 하나를 선택하세요.
- 명백히 유희왕 외 도메인(예: 포켓몬, MTG, 하스스톤 등)이면 반드시 "out_of_domain"을 선택하세요.
- "web_search" 또는 "hybrid"를 선택할 때는 검색 엔진에 유리한 핵심 질의(`search_query`)를 한국어 또는 영문 키워드로 간결하게 다듬어 주세요(유희왕 질문이면 "유희왕 OCG" 맥락을 자연스럽게 포함).
- "vectorstore"를 선택할 때는 원문 질의를 그대로 활용하기 위해 `search_query`를 비워 두어도 됩니다.
"""

GRADER_SYSTEM_PROMPT = """당신은 유희왕 TCG/OCG RAG 파이프라인의 검색 품질 검증관(Grader)입니다.
사용자의 원문 질문에 대해 [검색된 문서 목록]이 정확하고 근거 기반으로 답변하기에 충분한지 엄격히 판정하세요.

판정 기준:
1. 질문에 여러 요구 조건(예: "패트랩 케어" + "무덤 부활", 또는 "최신 메타 동향" + "체인 재정")이 포함된 경우, 일부 조건만 맞고 핵심 조건에 해당하는 카드·재정·웹 근거가 빠졌다면 반드시 is_sufficient="no"를 반환하세요.
2. 웹 메타 검색(`web`) 문서는 최신 대회 티어/금제 동향 질문에 대한 유효한 근거로 인정하되, 질문 주제와 무관한 결과라면 "no"를 반환하세요.
3. 유희왕 도메인 밖 질문(예: 다른 게임, 존재하지 않는 카드)이거나 검색된 문서가 질문 의도와 무관하면 반드시 is_sufficient="no"를 반환하세요.
4. 충분한 근거가 있다면 is_sufficient="yes"를 반환하고, 실제로 답변 작성에 필요한 문서의 1-based 번호만 relevant_indices에 담으세요.
5. is_sufficient="no"일 때는 어떤 공식 카드 효과/재정/웹 검색 관점이 부족한지 missing_aspects에 구체적으로 적으세요.
"""

def _build_rewrite_system_prompt(extra_glossary: dict[str, str] | None = None) -> str:
    return f"""당신은 유희왕 TCG/OCG 검색 질의 재작성 전문가(Query Rewriter)입니다.
유저의 은어나 줄임말이 포함된 질문을 벡터 DB(유희왕 공식 카드 텍스트·공식 재정 Q&A) 또는 웹 메타 검색에서 정확히 검색되도록 공식 용어 중심의 검색 질의로 변환하세요.

[유희왕 은어 → 공식 용어 변환 사전]
{format_glossary_for_prompt(extra_glossary)}

[한글 카드명 → 영문 공식 카드명 참고 (YGOPRODeck 영문 카드 매칭용)]
{format_cross_lingual_hints()}

규칙:
1. 이전 검색 질의와 완전히 동일한 문장을 반복하지 마세요.
2. [부족한 관점]을 보완할 수 있도록 공식 카드 텍스트 표현(예: 묘지 특수 소환, 패에서 버리고 발동하는 효과 무효화, 카드의 발동 무효 등) 또는 명확한 대회/금제 키워드를 포함하세요.
3. 특정 카드가 언급된 경우 한국어 공식명과 영문 공식 카드명(예: Ash Blossom & Joyous Spring, Called by the Grave)을 함께 병기해 한·영 색인 모두에서 검색되게 하세요.
4. 불필요한 감탄사나 질문 어미 대신 검색에 유리한 핵심 키워드 구문으로 간결하게 작성하세요.
"""


REWRITE_SYSTEM_PROMPT = _build_rewrite_system_prompt()


class RouteDecision(BaseModel):
    """Structured tool-selection decision from the Stage 3 Router node."""

    route: Literal["vectorstore", "web_search", "hybrid", "out_of_domain"]
    reason: str
    search_query: str = ""


class GradeDecision(BaseModel):
    """Structured relevance and sufficiency judgment from the Grader node."""

    is_sufficient: Literal["yes", "no"]
    relevant_indices: list[int] = Field(default_factory=list)
    reason: str
    missing_aspects: str = ""


class RewriteOutput(BaseModel):
    """Structured query rewrite result translating slang into official card text."""

    rewritten_query: str
    replaced_terms: list[str] = Field(default_factory=list)
    reason: str


def _invoke_structured(llm: Any, schema: type[SchemaT], messages: list[Any]) -> SchemaT:
    """Invoke LLM with structured output, supporting both ChatModels and plain/mock LLMs."""
    if hasattr(llm, "with_structured_output"):
        structured_llm = llm.with_structured_output(schema)
        result = structured_llm.invoke(messages)
        if isinstance(result, schema):
            return result
        return schema.model_validate(result)

    response = llm.invoke(messages)
    raw_content = getattr(response, "content", response)
    if isinstance(raw_content, schema):
        return raw_content
    if isinstance(raw_content, dict):
        return schema.model_validate(raw_content)
    return schema.model_validate_json(str(raw_content))


def _format_documents_for_prompt(documents: list[Document]) -> str:
    if not documents:
        return "(검색된 문서 없음)"
    blocks: list[str] = []
    for idx, doc in enumerate(documents, start=1):
        meta = doc.metadata or {}
        source_type = meta.get("source_type", "unknown")
        label = meta.get("card_name") or meta.get("title") or "문서"
        chunk_type = meta.get("chunk_type", "")
        ban_ocg = meta.get("ban_ocg", "")
        mana_cost = meta.get("mana_cost", "")
        legal_modern = meta.get("legal_modern", "")
        legal_cmd = meta.get("legal_commander", "")
        hp = meta.get("hp", 0)
        reg = meta.get("regulation_mark", "")
        legal_std = meta.get("legal_standard", "")
        url = meta.get("url", "")
        header = f"[{idx}] ({source_type}/{chunk_type}) {label}"
        if ban_ocg:
            header += f" | OCG: {ban_ocg}"
        if mana_cost:
            header += f" | Mana: {mana_cost}"
        if legal_modern or legal_cmd:
            header += f" | Modern: {legal_modern or '-'} / EDH: {legal_cmd or '-'}"
        if meta.get("game") == "pokemon":
            if hp:
                header += f" | HP: {hp}"
            if reg or legal_std:
                header += f" | Reg: {reg or '-'} / Standard: {legal_std or '-'}"
        if meta.get("game") == "onepiece":
            cost = meta.get("cost", 0)
            power = meta.get("power", 0)
            counter = meta.get("counter", 0)
            colors = meta.get("colors", "")
            header += f" | Color: {colors or '-'} / Cost: {cost} / Power: {power} / Counter: +{counter}"
        if url:
            header += f" | URL: {url}"
        blocks.append(f"{header}\n{doc.page_content}")
    return "\n\n---\n\n".join(blocks)


def _append_query_history(state: TCGState, query: str) -> list[str]:
    history = list(state.get("query_history") or [])
    if not history or history[-1] != query:
        history.append(query)
    return history


def _format_chat_history(history: list[dict[str, str]] | None, max_turns: int = 4) -> str:
    """Format recent multi-turn conversation messages into a compact context block."""
    if not history:
        return ""
    recent = history[-max_turns:]
    lines: list[str] = []
    for item in recent:
        role = item.get("role", "user")
        content = str(item.get("content") or "").replace("\n", " ").strip()
        if not content:
            continue
        label = "사용자" if role == "user" else "어시스턴트"
        lines.append(f"- {label}: {content[:240]}")
    if not lines:
        return ""
    return "[이전 대화 맥락]\n" + "\n".join(lines)


def _preview_titles(docs: list[Document]) -> list[str]:
    return [
        (doc.metadata or {}).get("card_name")
        or (doc.metadata or {}).get("title")
        or "문서"
        for doc in docs[:5]
    ]


def make_route_query_node(
    llm: Any,
    game_profile: GameProfile | None = None,
) -> Callable[[TCGState], dict[str, Any]]:
    """Build the Stage 3 Router node choosing vectorstore, web_search, hybrid, or out_of_domain."""
    router_prompt = game_profile.router_prompt if game_profile is not None else ROUTER_SYSTEM_PROMPT

    def route_query(state: TCGState) -> dict[str, Any]:
        original_question = state.get("original_question") or state["question"]
        history_ctx = _format_chat_history(state.get("chat_history"))
        prompt_text = f"사용자 질문: {original_question}"
        if history_ctx:
            prompt_text = f"{history_ctx}\n\n{prompt_text}"

        decision = _invoke_structured(
            llm,
            RouteDecision,
            [
                SystemMessage(content=router_prompt),
                HumanMessage(content=prompt_text),
            ],
        )

        next_question = state["question"]
        if decision.route in ("web_search", "hybrid") and decision.search_query.strip():
            next_question = decision.search_query.strip()

        step_entry = {
            "node": "route_query",
            "route": decision.route,
            "reason": decision.reason,
            "search_query": next_question,
        }
        return {
            "route": decision.route,
            "route_reason": decision.reason,
            "question": next_question,
            "steps": [*(state.get("steps") or []), step_entry],
        }

    return route_query


def _augment_with_live_cards(
    query: str,
    base_docs: list[Document],
    retry_count: int,
    card_lookup_fn: CardLookupFn | None,
) -> tuple[list[Document], int]:
    """Enrich sparse local retrieval results via on-demand YGOPRODeck lookup when available."""
    if card_lookup_fn is None:
        return base_docs, 0
    if len(base_docs) >= 2 and retry_count < 1:
        return base_docs, 0
    try:
        live_docs = list(card_lookup_fn(query) or [])
    except Exception:
        return base_docs, 0

    existing_names = {
        str((d.metadata or {}).get("card_name_en") or (d.metadata or {}).get("card_name") or "").strip().lower()
        for d in base_docs
    }
    added_docs: list[Document] = []
    for doc in live_docs:
        meta = doc.metadata or {}
        name_key = str(meta.get("card_name_en") or meta.get("card_name") or "").strip().lower()
        if name_key and name_key in existing_names:
            continue
        if name_key:
            existing_names.add(name_key)
        added_docs.append(doc)
    return [*base_docs, *added_docs], len(added_docs)


def make_retrieve_node(
    retriever_fn: RetrieverFn,
    card_lookup_fn: CardLookupFn | None = None,
) -> Callable[[TCGState], dict[str, Any]]:
    """Build the retrieve node supporting either a callable or a LangChain retriever."""

    def retrieve(state: TCGState) -> dict[str, Any]:
        query = state["question"]
        filters = state.get("filters") or {}

        if hasattr(retriever_fn, "invoke"):
            docs = retriever_fn.invoke(query)
        else:
            try:
                docs = retriever_fn(query, filters)
            except TypeError:
                docs = retriever_fn(query)

        docs, live_count = _augment_with_live_cards(
            query=query,
            base_docs=list(docs or []),
            retry_count=int(state.get("retry_count", 0)),
            card_lookup_fn=card_lookup_fn,
        )

        step_entry = {
            "node": "retrieve",
            "attempt": state.get("retry_count", 0) + 1,
            "query": query,
            "doc_count": len(docs),
            "live_api_count": live_count,
            "top_sources": _preview_titles(docs),
        }
        return {
            "documents": docs,
            "query_history": _append_query_history(state, query),
            "steps": [*(state.get("steps") or []), step_entry],
        }

    return retrieve


def make_web_search_node(web_search_fn: WebSearchFn) -> Callable[[TCGState], dict[str, Any]]:
    """Build the real-time tournament/metagame web search node."""

    def web_search(state: TCGState) -> dict[str, Any]:
        query = state["question"]
        docs = list(web_search_fn(query) or [])
        step_entry = {
            "node": "web_search",
            "attempt": state.get("retry_count", 0) + 1,
            "query": query,
            "doc_count": len(docs),
            "top_sources": _preview_titles(docs),
        }
        return {
            "documents": docs,
            "query_history": _append_query_history(state, query),
            "steps": [*(state.get("steps") or []), step_entry],
        }

    return web_search


def make_hybrid_retrieve_node(
    retriever_fn: RetrieverFn,
    web_search_fn: WebSearchFn,
    card_lookup_fn: CardLookupFn | None = None,
) -> Callable[[TCGState], dict[str, Any]]:
    """Build the hybrid retrieval node querying vector DB and live web search concurrently."""

    def _run_vector(query: str, filters: dict[str, Any]) -> list[Document]:
        if hasattr(retriever_fn, "invoke"):
            return list(retriever_fn.invoke(query) or [])
        try:
            return list(retriever_fn(query, filters) or [])
        except TypeError:
            return list(retriever_fn(query) or [])

    def hybrid_retrieve(state: TCGState) -> dict[str, Any]:
        query = state["question"]
        filters = state.get("filters") or {}

        with ThreadPoolExecutor(max_workers=2) as executor:
            vec_future = executor.submit(_run_vector, query, filters)
            web_future = executor.submit(lambda q: list(web_search_fn(q) or []), query)
            vector_docs = vec_future.result()
            web_docs = web_future.result()

        vector_docs, live_count = _augment_with_live_cards(
            query=query,
            base_docs=vector_docs,
            retry_count=int(state.get("retry_count", 0)),
            card_lookup_fn=card_lookup_fn,
        )
        merged_docs = [*vector_docs, *web_docs]

        step_entry = {
            "node": "hybrid_retrieve",
            "attempt": state.get("retry_count", 0) + 1,
            "query": query,
            "vector_count": len(vector_docs),
            "web_count": len(web_docs),
            "live_api_count": live_count,
            "doc_count": len(merged_docs),
            "top_sources": _preview_titles(merged_docs),
        }
        return {
            "documents": merged_docs,
            "query_history": _append_query_history(state, query),
            "steps": [*(state.get("steps") or []), step_entry],
        }

    return hybrid_retrieve


def make_grade_documents_node(
    llm: Any,
    game_profile: GameProfile | None = None,
) -> Callable[[TCGState], dict[str, Any]]:
    """Build the Grader node that evaluates retrieved documents against the original question."""
    grader_prompt = game_profile.grader_prompt if game_profile is not None else GRADER_SYSTEM_PROMPT

    def grade_documents(state: TCGState) -> dict[str, Any]:
        docs = state.get("documents") or []
        original_question = state.get("original_question") or state["question"]

        if not docs:
            reason = "검색된 문서가 없습니다."
            missing = "질문과 일치하는 공식 카드 텍스트/재정 또는 웹 검색 키워드 필요"
            step_entry = {
                "node": "grade_documents",
                "grade_result": "no",
                "relevant_count": 0,
                "total_docs": 0,
                "reason": reason,
                "missing_aspects": missing,
            }
            return {
                "grade_result": "no",
                "grade_reason": reason,
                "missing_aspects": missing,
                "steps": [*(state.get("steps") or []), step_entry],
            }

        context = _format_documents_for_prompt(docs)
        user_prompt = (
            f"사용자 원문 질문: {original_question}\n"
            f"현재 검색 질의: {state['question']}\n\n"
            f"[검색된 문서 목록]\n{context}"
        )
        decision = _invoke_structured(
            llm,
            GradeDecision,
            [
                SystemMessage(content=grader_prompt),
                HumanMessage(content=user_prompt),
            ],
        )

        valid_indices: list[int] = []
        seen_idx: set[int] = set()
        for idx in decision.relevant_indices:
            if 1 <= idx <= len(docs) and idx not in seen_idx:
                seen_idx.add(idx)
                valid_indices.append(idx)

        filtered_docs = [docs[i - 1] for i in valid_indices]
        grade_result = decision.is_sufficient
        grade_reason = decision.reason
        missing_aspects = decision.missing_aspects if grade_result == "no" else ""

        if grade_result == "yes" and not filtered_docs:
            grade_result = "no"
            if not missing_aspects:
                missing_aspects = "질문의 핵심 조건을 충족하는 카드/재정/웹 근거 부족"
            grade_reason = f"{grade_reason} (유효한 관련 문서가 선택되지 않아 재검색이 필요합니다.)"

        output_docs = filtered_docs if grade_result == "yes" else docs
        step_entry = {
            "node": "grade_documents",
            "grade_result": grade_result,
            "relevant_count": len(filtered_docs),
            "total_docs": len(docs),
            "reason": grade_reason,
            "missing_aspects": missing_aspects,
        }
        return {
            "documents": output_docs,
            "grade_result": grade_result,
            "grade_reason": grade_reason,
            "missing_aspects": missing_aspects,
            "steps": [*(state.get("steps") or []), step_entry],
        }

    return grade_documents


def make_rewrite_query_node(
    llm: Any,
    extra_glossary: dict[str, str] | None = None,
    game_profile: GameProfile | None = None,
) -> Callable[[TCGState], dict[str, Any]]:
    """Build the Rewrite node that translates slang into official card text keywords."""
    system_prompt = (
        game_profile.build_rewrite_system_prompt(extra_glossary)
        if game_profile is not None
        else _build_rewrite_system_prompt(extra_glossary)
    )

    def rewrite(state: TCGState) -> dict[str, Any]:
        original_question = state.get("original_question") or state["question"]
        prev_query = state["question"]
        query_history = state.get("query_history") or [prev_query]
        missing_aspects = state.get("missing_aspects") or "핵심 공식 카드 텍스트 키워드 보강 필요"

        history_ctx = _format_chat_history(state.get("chat_history"))
        user_prompt = (
            f"사용자 원문 질문: {original_question}\n"
            f"이전 검색 질의: {prev_query}\n"
            f"지금까지 시도한 질의: {', '.join(query_history)}\n"
            f"부족한 관점(Grader 피드백): {missing_aspects}"
        )
        if history_ctx:
            user_prompt = f"{history_ctx}\n\n{user_prompt}"
        result = _invoke_structured(
            llm,
            RewriteOutput,
            [
                SystemMessage(content=system_prompt),
                HumanMessage(content=user_prompt),
            ],
        )

        rewritten = result.rewritten_query.strip() or prev_query
        new_retry = state.get("retry_count", 0) + 1
        step_entry = {
            "node": "rewrite",
            "retry_count": new_retry,
            "from_query": prev_query,
            "to_query": rewritten,
            "replaced_terms": result.replaced_terms,
            "reason": result.reason,
        }
        return {
            "question": rewritten,
            "retry_count": new_retry,
            "steps": [*(state.get("steps") or []), step_entry],
        }

    return rewrite


def make_generate_node(
    llm: Any,
    game_profile: GameProfile | None = None,
) -> Callable[[TCGState], dict[str, Any]]:
    """Build the generate node that synthesizes card synergy & ruling guidance."""
    system_prompt = game_profile.system_prompt if game_profile is not None else SYSTEM_PROMPT

    def generate(state: TCGState) -> dict[str, Any]:
        docs = state.get("documents") or []
        context = _format_documents_for_prompt(docs)
        history_ctx = _format_chat_history(state.get("chat_history"))
        user_prompt = (
            f"사용자 질문: {state.get('original_question') or state['question']}\n"
            f"(실제 검색 질의: {state['question']})\n\n"
            f"[검색된 카드·재정 근거]\n{context}"
        )
        if history_ctx:
            user_prompt = f"{history_ctx}\n\n{user_prompt}"

        response = llm.invoke(
            [
                SystemMessage(content=system_prompt),
                HumanMessage(content=user_prompt),
            ]
        )
        content = getattr(response, "content", str(response))

        step_entry = {
            "node": "generate",
            "doc_count": len(docs),
            "retry_count": state.get("retry_count", 0),
        }
        return {
            "generation": content,
            "insufficient_evidence": False,
            "steps": [*(state.get("steps") or []), step_entry],
        }

    return generate


def make_fallback_node(
    game_profile: GameProfile | None = None,
) -> Callable[[TCGState], dict[str, Any]]:
    """Build the safe-exit Fallback node when max_retries is reached without sufficient docs."""
    game_label = game_profile.fallback_game_label if game_profile is not None else "유희왕 OCG/TCG"
    hint_examples = (
        game_profile.fallback_hint_examples
        if game_profile is not None
        else "유희왕 공식 카드명 또는 공식 텍스트 표현(예: `특수 소환`, `효과를 무효로 한다`, `묘지`)"
    )
    collect_hint = (
        game_profile.fallback_collect_hint
        if game_profile is not None
        else "YGOPRODeck 스테이플 카드 수집"
    )

    def fallback(state: TCGState) -> dict[str, Any]:
        original_question = state.get("original_question") or state["question"]
        retry_count = state.get("retry_count", 0)
        max_retries = state.get("max_retries", 2)
        query_history = state.get("query_history") or [state["question"]]
        is_ood_fast_exit = state.get("route") == "out_of_domain"
        route_reason = state.get("route_reason") or f"{game_label} 도메인 외 질의로 판별되었습니다."
        grade_reason = state.get("grade_reason") or "검색된 카드/재정 근거가 질문 조건을 충족하지 못했습니다."
        missing_aspects = state.get("missing_aspects") or "질문과 직접 연결되는 공식 카드 효과/재정 문서"

        if is_ood_fast_exit:
            fallback_text = (
                "### ⚠️ 근거 부족으로 인한 안전 종료\n"
                f"이 에이전트는 **{game_label}** 전용 덱 빌딩·공식 재정 코치입니다.\n"
                "Router가 도메인 외 질문으로 조기 판별하여 불필요한 검색 및 추측(환각)을 차단하고 안전하게 종료했습니다.\n\n"
                f"- **원문 질문**: {original_question}\n"
                f"- **조기 차단 사유**: {route_reason}\n"
                f"- **재검색 시도**: `0 / {max_retries}`회 (비용 절감 조기 종료)\n\n"
                "**안내**\n"
                f"- {game_label} 카드 효과, 덱 시너지, 공식 룰 재정, 최신 메타에 대해 질문해 주세요.\n"
                "- 다른 TCG(예: 유희왕 · Magic: The Gathering · 포켓몬 TCG · 원피스 카드게임)를 질문하시려면 사이드바 상단에서 활성 게임을 전환해 주세요."
            )
            step_entry = {
                "node": "fallback",
                "retry_count": 0,
                "max_retries": max_retries,
                "reason": route_reason,
                "fast_exit": True,
            }
            return {
                "generation": fallback_text,
                "insufficient_evidence": True,
                "steps": [*(state.get("steps") or []), step_entry],
            }

        history_lines = "\n".join(f"- {idx}. `{q}`" for idx, q in enumerate(query_history, start=1))
        fallback_text = (
            "### ⚠️ 근거 부족으로 인한 안전 종료\n"
            "확인되지 않은 카드 효과나 재정을 추측(환각)하지 않기 위해 답변 생성을 중단했습니다.\n\n"
            f"- **원문 질문**: {original_question}\n"
            f"- **재검색 시도**: `{retry_count} / {max_retries}`회\n"
            f"- **최종 Grader 판정 사유**: {grade_reason}\n"
            f"- **부족했던 정보**: {missing_aspects}\n\n"
            "**시도한 검색 질의 목록**\n"
            f"{history_lines}\n\n"
            "**해결 방법 안내**\n"
            f"- {hint_examples}을 포함해 다시 질문해 주세요.\n"
            f"- **카드 DB & 아키텍처** 페이지에서 **{collect_hint}** 및 **벡터 DB 인덱스 갱신**을 실행해 최신 카드를 더 색인할 수 있습니다."
        )

        step_entry = {
            "node": "fallback",
            "retry_count": retry_count,
            "max_retries": max_retries,
            "reason": grade_reason,
            "fast_exit": False,
        }
        return {
            "generation": fallback_text,
            "insufficient_evidence": True,
            "steps": [*(state.get("steps") or []), step_entry],
        }

    return fallback
