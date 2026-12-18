"""Which pages does the assistant cite for a question about ONE project?

For each question this asks the model (needs a key; each run is one generation call) and records whether a
list page (/projects, /blog, /templates) or the home page was cited, and whether the project's own page or its
GitHub README was. Also checks, with retrieval only (no LLM call), that blog and project-list questions still
retrieve their list page. Run: python evals/run_citation_check.py [runs-per-question]
"""
import sys
import time
from pathlib import Path
from urllib.parse import urlparse

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ragshowcase.evaluation import with_retry
from ragshowcase.generate import answer, cited, prefer_specific
from ragshowcase.retrieve import retrieve

QUESTIONS = [
    ("pulsewatch", "What is PulseWatch?"),
    ("bookslot", "How does bookslot prevent double booking?"),
    ("notifyhub", "What does notifyhub use for GraphQL?"),
    ("flexcatalog", "Which database does FlexCatalog use?"),
    ("privacy-forge", "What makes privacy-forge's audit log tamper-evident?"),
    ("lexicon", "How does lexicon decide whether to refuse a question?"),
    ("bookslot", "What is the tech stack of bookslot?"),
    ("notifyhub", "Tell me about notifyhub."),
]
# questions that must keep a list page in the context (retrieval only, no LLM call)
KEEP = [
    ("/blog", "What has Ahmed written on his blog?"),
    ("/blog", "Does Ahmed write blog posts?"),
    ("/projects", "Which of Ahmed's projects use PostgreSQL?"),
    ("/templates", "What starter templates has Ahmed published?"),
]
LISTS = ("/projects", "/blog", "/templates")


def path(url: str | None) -> str:
    return urlparse(url or "").path.rstrip("/") or "/"


def robust(q: str, tries: int = 4):
    for i in range(tries):
        try:
            return with_retry(answer, q)
        except Exception as e:  # timeouts and 5xx from a busy free tier
            if i == tries - 1:
                raise
            print("  retry after", type(e).__name__, flush=True)
            time.sleep(15)


def main() -> int:
    runs = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    problems = 0
    print("Retrieval only: list pages that must survive the filter")
    for want, q in KEEP:
        kept = [path(c.url) for c, _ in prefer_specific(retrieve(q), question=q)]
        ok = want in kept
        problems += not ok
        print(f"  {'ok  ' if ok else 'FAIL'} {q!r} keeps {want}: {kept}")

    print("\nCitations for single-project questions")
    generic = own = total = 0
    for slug, q in QUESTIONS:
        for _ in range(runs):
            d = robust(q)
            urls = [s["url"] for s in cited(d["answer"], d["sources"]) if s["url"]]
            site = [path(u) for u in urls if "github.com" not in u]
            readme = any(slug in u for u in urls if "github.com" in u)
            g = any(p in LISTS or p == "/" for p in site)
            o = f"/projects/{slug}" in site or readme
            generic, own, total = generic + g, own + o, total + 1
            print(f"  {slug:14} list_or_home_cited={g!s:5} own_page_or_readme_cited={o!s:5} site_pages={sorted(set(site))}", flush=True)
            time.sleep(2)
    print(f"\nSUMMARY: list/home page cited in {generic}/{total}; the project's own page or README in {own}/{total}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
