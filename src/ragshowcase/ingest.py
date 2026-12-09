"""Ingestion: load files -> chunk -> embed -> save to the vector store."""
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


def _to_chunks(text, source, kind, url=None, title=None, page=None, start=0) -> list[Chunk]:
    label = title or source
    pieces = chunk_text(redact(text), settings.chunk_words, settings.chunk_overlap)
    # Prefix the title so every chunk carries its own context into the embedding.
    return [
        Chunk(f"{label}: {t}", source, start + i, page=page, url=url, kind=kind, title=label)
        for i, t in enumerate(pieces)
    ]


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


def load_sources(config_file: str, refresh: bool = False) -> list[Chunk]:
    """Web pages and GitHub READMEs listed in sources.yaml. Failures are warnings, not crashes."""
    cfg = yaml.safe_load(Path(config_file).read_text(encoding="utf-8")) or {}
    chunks: list[Chunk] = []
    site = cfg.get("site", "").rstrip("/")
    for page in cfg.get("pages", []):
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
