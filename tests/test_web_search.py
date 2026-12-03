from __future__ import annotations

from src.retrieval.web_search import WebSearchClient


def test_web_search_ddgs_default() -> None:
    class _FakeDDGS:
        def text(self, query: str, max_results: int = 4) -> list[dict]:
            assert "OCG" in query
            assert max_results == 2
            return [
                {
                    "title": "2026 OCG Tier List Report",
                    "href": "https://example.com/ocg-tier",
                    "body": "Snake-Eye and Fiendsmith lead recent tournaments.",
                },
                {
                    "title": "OCG Banlist Update",
                    "href": "https://example.com/banlist",
                    "body": "Latest limit regulations summary.",
                },
            ]

    client = WebSearchClient(tavily_api_key="", max_results=2, ddgs_cls=_FakeDDGS)
    assert client.provider_name == "ddgs"

    docs = client.search("Yu-Gi-Oh OCG tier list")
    assert len(docs) == 2
    assert docs[0].metadata["source_type"] == "web"
    assert docs[0].metadata["provider"] == "ddgs"
    assert docs[0].metadata["url"] == "https://example.com/ocg-tier"
    assert "Snake-Eye" in docs[0].page_content


def test_web_search_tavily_when_key_set() -> None:
    class _FakeTavily:
        def __init__(self, api_key: str) -> None:
            assert api_key == "tvly-test-key"

        def search(self, query: str, max_results: int = 4, search_depth: str = "basic") -> dict:
            assert search_depth == "basic"
            return {
                "results": [
                    {
                        "title": "YCS Top Cut Breakdown",
                        "url": "https://example.com/ycs",
                        "content": "Maxx C and Called by the Grave remain staples.",
                    }
                ]
            }

    client = WebSearchClient(tavily_api_key="tvly-test-key", max_results=3, tavily_cls=_FakeTavily)
    assert client.provider_name == "tavily"

    docs = client.search("YCS top cut")
    assert len(docs) == 1
    assert docs[0].metadata["provider"] == "tavily"
    assert docs[0].metadata["url"] == "https://example.com/ycs"


def test_web_search_graceful_failure() -> None:
    class _BrokenDDGS:
        def text(self, query: str, max_results: int = 4) -> list[dict]:
            raise RuntimeError("network timeout")

    client = WebSearchClient(ddgs_cls=_BrokenDDGS)
    assert client.search("유희왕 대회 입상") == []
    assert client.search("   ") == []
