"""Ingestion: load files -> chunk -> embed -> save to the vector store."""
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import httpx
import yaml

from . import fetch
from .config import settings
from .embeddings import embed
from .redact import redact
from .store import Chunk, VectorStore

SUPPORTED = {".md", ".txt", ".pdf"}


def chunk_text(text: str, size: int = 200, overlap: int = 40) -> list[str]:
    """Split text into word-based chunks with overlap."""
    if overlap >= size:
        raise ValueError("overlap must be smaller than size")
    words = text.split()
    chunks, step = [], size - overlap
    for start in range(0, len(words), step):
        piece = words[start : start + size]
        if piece:
            chunks.append(" ".join(piece))
        if start + size >= len(words):
            break
    return chunks


def read_units(path: Path) -> list[tuple[int | None, str]]:
    """Return (page, text) units. Text files are a single unit with page=None."""
    if path.suffix.lower() == ".pdf":
        from pypdf import PdfReader

        return [(i + 1, page.extract_text() or "") for i, page in enumerate(PdfReader(path).pages)]
    return [(None, path.read_text(encoding="utf-8"))]


HEADING = re.compile(r"^\s{0,3}#{1,4}\s+(\S.*?)\s*#*\s*$")


def split_sections(text: str) -> list[tuple[str, str]]:
    """Split on heading lines ("## Award", as fetch.html_to_text and Markdown produce) into (heading, body) pairs.

    Text before the first heading gets an empty heading. Headings inside code fences are ignored, and a
    heading with no body of its own is dropped. Text with no headings comes back as one section.
    """
    sections: list[tuple[str, str]] = []
    heading, body, fenced = "", [], False

    def flush():
        joined = " ".join(b for b in body if b)
        if joined.strip():
            sections.append((heading, joined))

    for line in text.splitlines():
        if line.lstrip().startswith("```"):
            fenced = not fenced
        m = None if fenced else HEADING.match(line)
        if m:
            flush()
            heading, body = m.group(1), []
        else:
            body.append(line.strip())
    flush()
    return sections


def pack_sections(sections: list[tuple[str, str]], limit: int) -> list[tuple[str, str]]:
    """Merge neighbouring short sections while the result stays within `limit` words (0 = no merging)."""
    if limit <= 0:
        return sections
    packed: list[tuple[list[str], list[str]]] = []
    for heading, body in sections:
        if packed and len(" ".join(packed[-1][1]).split()) + len(body.split()) <= limit:
            packed[-1][0].append(heading)
            packed[-1][1].append(body)
        else:
            packed.append(([heading], [body]))
    return [(", ".join(h for h in hs if h), " ".join(bs)) for hs, bs in packed]


def _to_chunks(text, source, kind, url=None, title=None, page=None, start=0) -> list[Chunk]:
    """Chunk section by section, so a short section (an award, a degree) is not averaged into a long
    neighbour. Every chunk is prefixed with the page title and its heading, which carries its own
    context into the embedding."""
    label = title or source
    chunks: list[Chunk] = []
    for heading, body in pack_sections(split_sections(redact(text)), settings.pack_words):
        prefix = f"{label} / {heading}" if heading else label
        for t in chunk_text(body, settings.chunk_words, settings.chunk_overlap):
            chunks.append(Chunk(f"{prefix}: {t}", source, start + len(chunks), page=page, url=url, kind=kind, title=label))
    return chunks


def load_local(folder: str) -> list[Chunk]:
    chunks: list[Chunk] = []
    for path in sorted(Path(folder).rglob("*")):
        if path.suffix.lower() not in SUPPORTED:
            continue
        n = 0
        for page, text in read_units(path):
            new = _to_chunks(text, path.name, "document", title=path.name, page=page, start=n)
            chunks += new
            n += len(new)
    return chunks


def feed_pages(cfg: dict, refresh: bool = False) -> tuple[list[dict], list[str]]:
    """Pages linked from the site's RSS feeds (so a new blog post needs no edit here), and the feeds that failed.

    Only links on the configured site are taken."""
    site = cfg.get("site", "").rstrip("/")
    pages: list[dict] = []
    failed: list[str] = []
    for feed in cfg.get("feeds", []):
        url = site + feed["path"]
        try:
            root = ET.fromstring(fetch.get(url, refresh))
        except (httpx.HTTPError, OSError, ET.ParseError) as e:
            print(f"  ! skipped feed {url}: {e}")
            failed.append(url)
            continue
        for item in root.iter("item"):
            link = (item.findtext("link") or "").strip()
            if link.startswith(site + "/"):
                pages.append({"path": link[len(site) :].rstrip("/"), "kind": feed.get("kind", "page")})
    return pages, failed


def load_sources(config_file: str, refresh: bool = False) -> list[Chunk]:
    """Web pages and GitHub READMEs listed in sources.yaml. Failures are warnings, not crashes."""
    cfg = yaml.safe_load(Path(config_file).read_text(encoding="utf-8")) or {}
    chunks: list[Chunk] = []
    site = cfg.get("site", "").rstrip("/")
    for page in cfg.get("pages", []) + feed_pages(cfg, refresh)[0]:
        url = site + page["path"]
        try:
            title, text = fetch.html_to_text(fetch.get(url, refresh))
        except (httpx.HTTPError, OSError) as e:  # network/HTTP errors: keep going with other sources
            print(f"  ! skipped {url}: {e}")
            continue
        chunks += _to_chunks(text, url, page.get("kind", "page"), url=url, title=title.split("|")[0].strip() or url)
    gh = cfg.get("github") or {}
    for repo in gh.get("repos", []):
        raw = f"https://raw.githubusercontent.com/{gh['owner']}/{repo}/HEAD/README.md"
        try:
            text = fetch.get(raw, refresh)
        except (httpx.HTTPError, OSError) as e:
            print(f"  ! skipped README of {repo}: {e}")
            continue
        chunks += _to_chunks(text, repo, "repo", url=f"https://github.com/{gh['owner']}/{repo}", title=f"{repo} (GitHub README)")
    return chunks


def ingest(folder: str | None = "data/docs", refresh: bool = False) -> int:
    chunks: list[Chunk] = []
    if Path(settings.sources_file).exists():
        chunks += load_sources(settings.sources_file, refresh)
    if folder and Path(folder).exists():
        chunks += load_local(folder)
    if not chunks:
        raise SystemExit("Nothing to index: check sources.yaml, network access, or data/docs/")
    VectorStore(embed([c.text for c in chunks]), chunks).save(settings.index_dir)
    return len(chunks)
