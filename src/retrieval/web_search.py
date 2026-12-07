from __future__ import annotations

from typing import Any, Callable

from langchain_core.documents import Document

from src.observability.logging_config import get_logger

logger = get_logger(__name__)


class WebSearchClient:
    """Real-time tournament & metagame web search wrapper (Tavily with free DDGS fallback)."""

    def __init__(
        self,
        tavily_api_key: str = "",
        max_results: int = 4,
        ddgs_cls: Any | None = None,
        tavily_cls: Any | None = None,
    ) -> None:
        self.tavily_api_key = tavily_api_key.strip()
        self.max_results = max_results
        self._ddgs_cls = ddgs_cls
        self._tavily_cls = tavily_cls

    @property
    def provider_name(self) -> str:
        return "tavily" if self.tavily_api_key else "ddgs"

    def search(self, query: str, max_results: int | None = None) -> list[Document]:
        """Execute web search and return LangChain Documents; return [] on errors."""
        limit = max_results or self.max_results
        clean_query = query.strip()
        if not clean_query:
            return []

        try:
            if self.tavily_api_key:
                return self._search_tavily(clean_query, limit)
            return self._search_ddgs(clean_query, limit)
        except Exception as exc:
            logger.warning(
                "Web search failed (%s) for query=%r: %s",
                self.provider_name,
                clean_query,
                exc,
            )
            return []

    def _search_tavily(self, query: str, limit: int) -> list[Document]:
        tavily_cls = self._tavily_cls
        if tavily_cls is None:
            from tavily import TavilyClient

            tavily_cls = TavilyClient

        client = tavily_cls(api_key=self.tavily_api_key)
        payload = client.search(query=query, max_results=limit, search_depth="basic")
        raw_results = payload.get("results", []) if isinstance(payload, dict) else []

        docs: list[Document] = []
        for item in raw_results[:limit]:
            title = str(item.get("title") or "웹 검색 결과").strip()
            url = str(item.get("url") or "").strip()
            snippet = str(item.get("content") or item.get("snippet") or "").strip()
            docs.append(self._to_document(title=title, url=url, snippet=snippet, provider="tavily"))
        return docs

    def _search_ddgs(self, query: str, limit: int) -> list[Document]:
        ddgs_cls = self._ddgs_cls
        if ddgs_cls is None:
            from ddgs import DDGS

            ddgs_cls = DDGS

        raw_results = list(ddgs_cls().text(query, max_results=limit) or [])
        docs: list[Document] = []
        for item in raw_results[:limit]:
            title = str(item.get("title") or "웹 검색 결과").strip()
            url = str(item.get("href") or item.get("url") or "").strip()
            snippet = str(item.get("body") or item.get("snippet") or "").strip()
            docs.append(self._to_document(title=title, url=url, snippet=snippet, provider="ddgs"))
        return docs

    @staticmethod
    def _to_document(title: str, url: str, snippet: str, provider: str) -> Document:
        content = f"[웹 메타 검색] {title}\nURL: {url}\n내용: {snippet}"
        return Document(
            page_content=content,
            metadata={
                "source_type": "web",
                "title": title,
                "card_name": title,
                "url": url,
                "chunk_type": "web_meta",
                "provider": provider,
                "ban_ocg": "",
            },
        )


def create_web_search_fn(
    tavily_api_key: str = "",
    max_results: int = 4,
) -> Callable[[str], list[Document]]:
    """Create a callable web search function for LangGraph nodes."""
    client = WebSearchClient(tavily_api_key=tavily_api_key, max_results=max_results)
    return client.search
