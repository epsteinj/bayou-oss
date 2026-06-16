"""web_search tool: DuckDuckGo HTML search, no API key.

Uses the `duckduckgo-search` package (DDGS) which scrapes DDG's HTML
endpoint. May rate-limit under heavy use; that's the trade for no auth.
"""

from __future__ import annotations

from typing import Any

from bayou.tools.registry import Tool


def _run(args: dict[str, Any]) -> str:
    query = args["query"]
    max_results = int(args.get("max_results", 8))
    region = args.get("region", "us-en")
    safesearch = args.get("safesearch", "moderate")

    # The package was renamed from `duckduckgo_search` → `ddgs` in 2025.
    # Try the new name first, fall back to the legacy import so existing
    # installs keep working.
    try:
        from ddgs import DDGS  # type: ignore[import-not-found]
    except ImportError:
        try:
            from duckduckgo_search import DDGS  # type: ignore[import-not-found]
        except ImportError:
            return (
                "ERROR: ddgs package missing. Install with: uv pip install ddgs"
            )

    try:
        with DDGS() as ddgs:
            results = list(
                ddgs.text(
                    query,
                    region=region,
                    safesearch=safesearch,
                    max_results=max_results,
                )
            )
    except Exception as e:
        return f"ERROR: search failed: {type(e).__name__}: {e}"

    if not results:
        return f"(no results for {query!r})"

    out = [f"# Search: {query!r}\n"]
    for i, r in enumerate(results, 1):
        title = r.get("title", "?")
        href = r.get("href", "?")
        body = r.get("body", "")
        out.append(f"{i}. {title}")
        out.append(f"   {href}")
        if body:
            out.append(f"   {body}")
        out.append("")
    return "\n".join(out)


WEB_SEARCH = Tool(
    name="web_search",
    description=(
        "USE THIS WHEN: the question is about current events, who currently "
        "holds a position, recent versions of software, latest documentation, "
        "today's news, prices, or anything time-sensitive. ALWAYS prefer this "
        "over answering from internal knowledge — your training data is stale. "
        "Returns top results (title + URL + snippet) from DuckDuckGo with no "
        "API key. Follow up with web_fetch on the most promising URL to read "
        "the full page."
    ),
    parameters={
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "What to search for."},
            "max_results": {"type": "integer", "default": 8},
        },
        "required": ["query"],
    },
    execute=_run,
)
