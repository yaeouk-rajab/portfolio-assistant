import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    llm_provider: str = os.getenv("RAG_LLM_PROVIDER", "gemini")  # gemini|groq|openrouter|ollama|anthropic
    model: str = os.getenv("RAG_MODEL", "")  # empty -> provider default (see llm.py)
    # The eval judges can use a different provider/model than the one that writes answers (empty = same).
    judge_provider: str = os.getenv("RAG_JUDGE_PROVIDER", "")
    judge_model: str = os.getenv("RAG_JUDGE_MODEL", "")
    embed_model: str = os.getenv("RAG_EMBED_MODEL", "BAAI/bge-small-en-v1.5")
    embed_backend: str = os.getenv("RAG_EMBED_BACKEND", "fastembed")  # or "hash" (offline, lexical)
    hybrid: bool = os.getenv("RAG_HYBRID", "1") == "1"  # fuse BM25 keywords with vector search
    pack_words: int = int(os.getenv("RAG_PACK_WORDS", "130"))  # pack short neighbouring sections up to N words (0 = one chunk run per section)
    top_k: int = int(os.getenv("RAG_TOP_K", "6"))
    # Overview pages whose chunks are dropped when a question is about one page under any of them (see generate.prefer_specific).
    list_pages: tuple = tuple(p for p in os.getenv("RAG_LIST_PAGES", "/projects,/blog,/templates").split(",") if p)
    index_dir: str = os.getenv("RAG_INDEX_DIR", "index")
    sources_file: str = os.getenv("RAG_SOURCES", "sources.yaml")
    cache_dir: str = os.getenv("RAG_CACHE_DIR", ".cache")
    # --- public-endpoint protection ---
    max_question_chars: int = int(os.getenv("RAG_MAX_QUESTION_CHARS", "500"))
    rate_per_minute: int = int(os.getenv("RAG_RATE_PER_MIN", "6"))  # per IP
    rate_per_hour: int = int(os.getenv("RAG_RATE_PER_HOUR", "30"))  # per IP
    daily_cap: int = int(os.getenv("RAG_DAILY_CAP", "300"))  # all visitors, UTC day
    trust_proxy: bool = os.getenv("RAG_TRUST_PROXY", "0") == "1"  # behind a proxy you control
    # Header your platform sets (and overwrites) with the real client IP, e.g. CF-Connecting-IP on
    # Render, Fly-Client-IP on Fly. Preferred over X-Forwarded-For, which clients can pre-fill.
    client_ip_header: str = os.getenv("RAG_CLIENT_IP_HEADER", "")
    proxy_hops: int = int(os.getenv("RAG_PROXY_HOPS", "1"))  # fallback: Nth entry from the RIGHT of X-Forwarded-For
    allowed_origins: tuple = tuple(
        o for o in os.getenv("RAG_ALLOWED_ORIGINS", "https://ahmed-rajab-developer.com,http://localhost:4321").split(",") if o
    )
    chunk_words: int = 150
    chunk_overlap: int = 30


settings = Settings()
