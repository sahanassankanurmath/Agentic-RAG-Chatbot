from __future__ import annotations

from dataclasses import dataclass


@dataclass
class WebResult:
    title: str
    url: str
    snippet: str


def search_web(query: str, max_results: int = 5) -> list[WebResult]:
    """Run a lightweight web search fallback.

    This is optional. If the dependency is unavailable or the provider fails, the
    app returns an empty list and keeps the PDF-grounded answer path intact.
    """
    try:
        from duckduckgo_search import DDGS
    except Exception:
        return []

    results: list[WebResult] = []
    try:
        with DDGS() as ddgs:
            for item in ddgs.text(query, max_results=max_results):
                results.append(
                    WebResult(
                        title=item.get("title", "Untitled"),
                        url=item.get("href", ""),
                        snippet=item.get("body", ""),
                    )
                )
    except Exception:
        return []

    return results
