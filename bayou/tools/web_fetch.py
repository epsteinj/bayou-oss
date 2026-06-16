"""web_fetch tool: GET a URL and return the readable text content."""

from __future__ import annotations

import re
from html.parser import HTMLParser
from typing import Any

import httpx

from bayou.tools.registry import Tool


SKIP_TAGS = {"script", "style", "noscript", "head", "svg", "iframe"}


class _TextExtractor(HTMLParser):
    """Pull readable text out of an HTML document. Skips <script>, <style>,
    etc.; preserves block-tag boundaries as newlines so paragraph structure
    survives."""

    BLOCK_TAGS = {
        "p", "div", "br", "li", "ul", "ol",
        "h1", "h2", "h3", "h4", "h5", "h6",
        "section", "article", "header", "footer",
        "pre", "blockquote", "tr",
    }

    def __init__(self) -> None:
        super().__init__()
        self._parts: list[str] = []
        self._skip = 0

    def handle_starttag(self, tag, attrs):
        if tag in SKIP_TAGS:
            self._skip += 1
        elif tag in self.BLOCK_TAGS:
            self._parts.append("\n")

    def handle_endtag(self, tag):
        if tag in SKIP_TAGS and self._skip > 0:
            self._skip -= 1
        elif tag in self.BLOCK_TAGS:
            self._parts.append("\n")

    def handle_data(self, data):
        if self._skip == 0 and data.strip():
            self._parts.append(data)

    def text(self) -> str:
        raw = "".join(self._parts)
        # Collapse runs of spaces, then trim each line, then collapse blank-line runs.
        raw = re.sub(r"[ \t]+", " ", raw)
        lines = [ln.strip() for ln in raw.splitlines()]
        out = "\n".join(lines)
        out = re.sub(r"\n{3,}", "\n\n", out)
        return out.strip()


def _run(args: dict[str, Any]) -> str:
    url = args["url"]
    timeout = int(args.get("timeout", 20))
    max_chars = int(args.get("max_chars", 8000))
    try:
        r = httpx.get(
            url,
            timeout=timeout,
            follow_redirects=True,
            headers={"User-Agent": "bayou/0.1 (https://github.com/yourname/bayou)"},
        )
        r.raise_for_status()
    except httpx.HTTPStatusError as e:
        return f"ERROR: HTTP {e.response.status_code} from {url}"
    except Exception as e:
        return f"ERROR: fetch failed: {type(e).__name__}: {e}"

    ctype = r.headers.get("content-type", "").lower()
    if "html" in ctype or "xml" in ctype:
        extractor = _TextExtractor()
        try:
            extractor.feed(r.text)
        except Exception:
            pass
        text = extractor.text()
    elif ctype.startswith("text/") or ctype.startswith("application/json"):
        text = r.text
    else:
        return f"ERROR: cannot extract text from content-type {ctype!r}"

    truncated = ""
    if len(text) > max_chars:
        text = text[:max_chars]
        truncated = f"\n\n…[truncated, original was {len(r.text):,} chars]"
    return f"URL: {url}\nContent-Type: {ctype}\nStatus: {r.status_code}\n\n{text}{truncated}"


WEB_FETCH = Tool(
    name="web_fetch",
    description=(
        "USE THIS WHEN: you have a specific URL to read in full (typically "
        "one the user mentioned or that came back from web_search). Returns "
        "the readable text of the page with scripts/styles stripped. Capped "
        "at max_chars to keep context manageable. For finding URLs, use "
        "web_search first."
    ),
    parameters={
        "type": "object",
        "properties": {
            "url": {"type": "string"},
            "max_chars": {"type": "integer", "default": 8000},
            "timeout": {"type": "integer", "default": 20},
        },
        "required": ["url"],
    },
    execute=_run,
)
