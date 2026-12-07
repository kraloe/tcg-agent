from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal

from langgraph.graph import END, START, StateGraph

from src.graph.nodes import (
    CardLookupFn,
    RetrieverFn,
    WebSearchFn,
    make_fallback_node,
    make_generate_node,
    make_grade_documents_node,
    make_hybrid_retrieve_node,
    make_retrieve_node,
    make_rewrite_query_node,
    make_route_query_node,
    make_web_search_node,
)
from src.graph.state import TCGState

if TYPE_CHECKING:
    from src.games.base import GameProfile


def build_stage1_graph(
    retriever_fn: RetrieverFn,
    llm: Any,
    game_profile: GameProfile | None = None,
):
    """Compile the Stage 1 linear RAG graph: START -> retrieve -> generate -> END."""
    builder = StateGraph(TCGState)
    builder.add_node("retrieve", make_retrieve_node(retriever_fn))
    builder.add_node("generate", make_generate_node(llm, game_profile=game_profile))

    builder.add_edge(START, "retrieve")
    builder.add_edge("retrieve", "generate")
    builder.add_edge("generate", END)
    return builder.compile()


def route_after_grading(state: TCGState) -> Literal["generate", "rewrite", "fallback"]:
    """Route based on Grader decision and retry_count limit."""
    if state.get("grade_result") == "yes":
        return "generate"
    if state.get("retry_count", 0) < state.get("max_retries", 2):
        return "rewrite"
    return "fallback"


def build_stage2_graph(
    retriever_fn: RetrieverFn,
    llm: Any,
    grader_llm: Any | None = None,
    rewriter_llm: Any | None = None,
    card_lookup_fn: CardLookupFn | None = None,
    extra_glossary: dict[str, str] | None = None,
    game_profile: GameProfile | None = None,
):
    """Compile the Stage 2 Agentic RAG graph with Grader + Rewrite cycle and safe fallback."""
    builder = StateGraph(TCGState)
    builder.add_node("retrieve", make_retrieve_node(retriever_fn, card_lookup_fn=card_lookup_fn))
    builder.add_node("grade_documents", make_grade_documents_node(grader_llm or llm, game_profile=game_profile))
    builder.add_node(
        "rewrite",
        make_rewrite_query_node(rewriter_llm or llm, extra_glossary=extra_glossary, game_profile=game_profile),
    )
    builder.add_node("generate", make_generate_node(llm, game_profile=game_profile))
    builder.add_node("fallback", make_fallback_node(game_profile=game_profile))

    builder.add_edge(START, "retrieve")
    builder.add_edge("retrieve", "grade_documents")
    builder.add_conditional_edges(
        "grade_documents",
        route_after_grading,
        {
            "generate": "generate",
            "rewrite": "rewrite",
            "fallback": "fallback",
        },
    )
    builder.add_edge("rewrite", "retrieve")
    builder.add_edge("generate", END)
    builder.add_edge("fallback", END)
    return builder.compile()


def route_after_router(state: TCGState) -> Literal["retrieve", "web_search", "hybrid_retrieve", "fallback"]:
    """Select retrieval tool node or OOD fast-exit based on Router decision."""
    route = state.get("route", "vectorstore")
    if route == "out_of_domain":
        return "fallback"
    if route == "web_search":
        return "web_search"
    if route == "hybrid":
        return "hybrid_retrieve"
    return "retrieve"


def route_after_rewrite(state: TCGState) -> Literal["retrieve", "web_search", "hybrid_retrieve"]:
    """Return to the currently routed retrieval tool after query rewriting."""
    route = state.get("route", "vectorstore")
    if route == "web_search":
        return "web_search"
    if route == "hybrid":
        return "hybrid_retrieve"
    return "retrieve"


def build_stage3_graph(
    retriever_fn: RetrieverFn,
    web_search_fn: WebSearchFn,
    llm: Any,
    router_llm: Any | None = None,
    grader_llm: Any | None = None,
    rewriter_llm: Any | None = None,
    card_lookup_fn: CardLookupFn | None = None,
    extra_glossary: dict[str, str] | None = None,
    game_profile: GameProfile | None = None,
):
    """Compile the Stage 3 Multi-Tool Agentic RAG graph with Router, Vector/Web/Hybrid, Grader, and Rewrite."""
    builder = StateGraph(TCGState)
    builder.add_node("route_query", make_route_query_node(router_llm or llm, game_profile=game_profile))
    builder.add_node("retrieve", make_retrieve_node(retriever_fn, card_lookup_fn=card_lookup_fn))
    builder.add_node("web_search", make_web_search_node(web_search_fn))
    builder.add_node(
        "hybrid_retrieve",
        make_hybrid_retrieve_node(retriever_fn, web_search_fn, card_lookup_fn=card_lookup_fn),
    )
    builder.add_node("grade_documents", make_grade_documents_node(grader_llm or llm, game_profile=game_profile))
    builder.add_node(
        "rewrite",
        make_rewrite_query_node(rewriter_llm or llm, extra_glossary=extra_glossary, game_profile=game_profile),
    )
    builder.add_node("generate", make_generate_node(llm, game_profile=game_profile))
    builder.add_node("fallback", make_fallback_node(game_profile=game_profile))

    builder.add_edge(START, "route_query")
    builder.add_conditional_edges(
        "route_query",
        route_after_router,
        {
            "retrieve": "retrieve",
            "web_search": "web_search",
            "hybrid_retrieve": "hybrid_retrieve",
            "fallback": "fallback",
        },
    )
    builder.add_edge("retrieve", "grade_documents")
    builder.add_edge("web_search", "grade_documents")
    builder.add_edge("hybrid_retrieve", "grade_documents")
    builder.add_conditional_edges(
        "grade_documents",
        route_after_grading,
        {
            "generate": "generate",
            "rewrite": "rewrite",
            "fallback": "fallback",
        },
    )
    builder.add_conditional_edges(
        "rewrite",
        route_after_rewrite,
        {
            "retrieve": "retrieve",
            "web_search": "web_search",
            "hybrid_retrieve": "hybrid_retrieve",
        },
    )
    builder.add_edge("generate", END)
    builder.add_edge("fallback", END)
    return builder.compile()


def get_mermaid_diagram(stage: int = 3) -> str:
    """Return the Mermaid diagram of Stage 1, Stage 2, or Stage 3 graph without API credentials."""
    if stage == 1:
        dummy_graph = build_stage1_graph(lambda _q, _f=None: [], object())
    elif stage == 2:
        dummy_graph = build_stage2_graph(lambda _q, _f=None: [], object())
    else:
        dummy_graph = build_stage3_graph(lambda _q, _f=None: [], lambda _q: [], object())
    return dummy_graph.get_graph().draw_mermaid()
