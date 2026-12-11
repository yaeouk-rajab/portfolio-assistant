"""Fetch web pages / GitHub READMEs, turn HTML into text, cache on disk."""
import hashlib
from html.parser import HTMLParser
from pathlib import Path

import httpx

from .config import settings

SKIP = {"script", "style", "nav", "header", "footer", "svg", "noscript"}
BLOCK = {"p", "div", "li", "section", "article", "h1", "h2", "h3", "h4", "pre", "br", "tr"}
HEADINGS = {"h1", "h2", "h3", "h4"}  # emitted as "## text" lines so the chunker can split on sections


class _Text(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.title = ""
        self._skip = 0
        self._in_title = False
        self._ignore_tag: str | None = None  # element marked data-rag-ignore (e.g. the chat widget)
        self._ignore_depth = 0

    def handle_starttag(self, tag, attrs):
        if self._ignore_tag:
            self._ignore_depth += tag == self._ignore_tag
            return
        if any(k == "data-rag-ignore" for k, _ in attrs):
            self._ignore_tag, self._ignore_depth = tag, 1
            return
        if tag in SKIP:
            self._skip += 1
        elif tag == "title":
            self._in_title = True
        elif tag in BLOCK:
            self.parts.append("\n")
            if tag in HEADINGS:
                self.parts.append("## ")

    def handle_endtag(self, tag):
        if self._ignore_tag:
            if tag == self._ignore_tag:
                self._ignore_depth -= 1
                if self._ignore_depth == 0:
                    self._ignore_tag = None
            return
        if tag in SKIP and self._skip:
            self._skip -= 1
        elif tag == "title":
            self._in_title = False
        elif tag in BLOCK:
            self.parts.append("\n")

    def handle_data(self, data):
        if self._ignore_tag:
            return
        if self._in_title:
            self.title += data
        elif not self._skip:
            self.parts.append(data)


def html_to_text(html: str) -> tuple[str, str]:
    """Return (title, visible text)."""
    p = _Text()
    p.feed(html)
    lines = (" ".join(line.replace("Skip to main content", "").split()) for line in "".join(p.parts).splitlines())
    return p.title.strip(), "\n".join(l for l in lines if l)


def get(url: str, refresh: bool = False) -> str:
    """GET with a simple on-disk cache."""
    cache = Path(settings.cache_dir) / (hashlib.sha1(url.encode()).hexdigest() + ".txt")
    if cache.exists() and not refresh:
        return cache.read_text(encoding="utf-8")
    r = httpx.get(url, follow_redirects=True, timeout=20, headers={"User-Agent": "rag-showcase/0.1"})
    r.raise_for_status()
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(r.text, encoding="utf-8")
    return r.text
