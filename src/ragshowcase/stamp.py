"""Content stamp: a hash of everything the index would be built from.

The Docker image builds the index in a cached layer, so a changed site or README does not
reach a rebuild on its own. A scheduled workflow runs this module; when the hash differs it
commits the new `index-stamp.txt`, which the Dockerfile copies in just before `rag ingest`.
A changed stamp busts that cache, so the host's auto-deploy rebuilds with fresh content.

    python -m ragshowcase.stamp            # rewrite index-stamp.txt if the content changed
    python -m ragshowcase.stamp --check    # report only, write nothing (exit 1 if it would change)
"""
import argparse
import hashlib
import sys
from pathlib import Path

import yaml

from .config import settings
from .ingest import feed_pages, load_sources
from .store import Chunk

STAMP_FILE = "index-stamp.txt"


class SourcesMissing(RuntimeError):
    """A listed source could not be fetched, so a hash of the remainder would be misleading."""


def expected_sources(config_file: str) -> set[str]:
    cfg = yaml.safe_load(Path(config_file).read_text(encoding="utf-8")) or {}
    site = cfg.get("site", "").rstrip("/")
    posts, failed_feeds = feed_pages(cfg)  # cached by the load_sources call before this
    want = {site + p["path"] for p in cfg.get("pages", []) + posts}
    want |= set(failed_feeds)  # no chunk carries a feed's URL, so a failed feed counts as missing
    want |= set((cfg.get("github") or {}).get("repos", []))
    return want


def content_hash(chunks: list[Chunk]) -> str:
    h = hashlib.sha256()
    for c in chunks:
        h.update(f"{c.source}\x1f{c.text}\x1e".encode())
    return "sha256:" + h.hexdigest()


def update(config_file: str, stamp_file: str, write: bool = True) -> tuple[bool, str]:
    """Return (changed, hash). Refuses to answer if any listed source failed to load."""
    chunks = load_sources(config_file, refresh=True)
    missing = expected_sources(config_file) - {c.source for c in chunks}
    if missing:
        # A site outage must not look like "content changed" and trigger a degraded rebuild.
        raise SourcesMissing(f"{len(missing)} source(s) failed to load: {sorted(missing)}")
    new = content_hash(chunks)
    path = Path(stamp_file)
    old = path.read_text(encoding="utf-8").strip() if path.exists() else ""
    changed = new != old
    if changed and write:
        path.write_text(new + "\n", encoding="utf-8")
    return changed, new


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="do not write the stamp file")
    ap.add_argument("--sources", default=settings.sources_file)
    ap.add_argument("--stamp", default=STAMP_FILE)
    a = ap.parse_args()
    try:
        changed, digest = update(a.sources, a.stamp, write=not a.check)
    except SourcesMissing as e:
        print(f"refusing to update the stamp: {e}", file=sys.stderr)
        sys.exit(2)
    print(f"{'changed' if changed else 'unchanged'} {digest}")
    if a.check and changed:
        sys.exit(1)


if __name__ == "__main__":
    main()
