import pytest

from ragshowcase import ingest, stamp
from ragshowcase.store import Chunk

CFG = """site: https://example.com
pages:
  - { path: /, kind: portfolio }
  - { path: /a, kind: project }
github:
  owner: me
  repos: [r1]
"""


def chunks(*texts):
    names = ["https://example.com/", "https://example.com/a", "r1"]
    return [Chunk(t, n, 0) for t, n in zip(texts, names, strict=False)]


@pytest.fixture
def setup(tmp_path, monkeypatch):
    cfg = tmp_path / "sources.yaml"
    cfg.write_text(CFG)
    state = {"chunks": chunks("home", "page a", "readme")}
    monkeypatch.setattr(stamp, "load_sources", lambda *_a, **_k: state["chunks"])
    return cfg, tmp_path / "index-stamp.txt", state


def test_hash_is_stable_and_sensitive_to_text_and_source():
    base = chunks("home", "page a", "readme")
    assert stamp.content_hash(base) == stamp.content_hash(chunks("home", "page a", "readme"))
    assert stamp.content_hash(base) != stamp.content_hash(chunks("home", "page a CHANGED", "readme"))
    assert stamp.content_hash(base) != stamp.content_hash(chunks("page a", "home", "readme"))


def test_first_run_writes_stamp_then_reports_unchanged(setup):
    cfg, stamp_file, _ = setup
    changed, digest = stamp.update(str(cfg), str(stamp_file))
    assert changed and stamp_file.read_text().strip() == digest
    changed2, digest2 = stamp.update(str(cfg), str(stamp_file))
    assert not changed2 and digest2 == digest


def test_content_change_rewrites_the_stamp(setup):
    cfg, stamp_file, state = setup
    _, before = stamp.update(str(cfg), str(stamp_file))
    state["chunks"] = chunks("home", "page a, edited", "readme")
    changed, after = stamp.update(str(cfg), str(stamp_file))
    assert changed and after != before and stamp_file.read_text().strip() == after


def test_check_mode_writes_nothing(setup):
    cfg, stamp_file, _ = setup
    changed, _ = stamp.update(str(cfg), str(stamp_file), write=False)
    assert changed and not stamp_file.exists()


def test_failed_source_refuses_and_leaves_stamp_untouched(setup):
    cfg, stamp_file, state = setup
    stamp.update(str(cfg), str(stamp_file))
    good = stamp_file.read_text()
    state["chunks"] = chunks("home", "page a")  # the README failed to load
    with pytest.raises(stamp.SourcesMissing, match="r1"):
        stamp.update(str(cfg), str(stamp_file))
    assert stamp_file.read_text() == good


def test_expected_sources_covers_pages_and_repos(setup):
    cfg, _, _ = setup
    assert stamp.expected_sources(str(cfg)) == {"https://example.com/", "https://example.com/a", "r1"}


def test_feed_posts_are_expected_and_a_broken_feed_is_missing(tmp_path, monkeypatch):
    cfg = tmp_path / "sources.yaml"
    cfg.write_text("site: https://example.com\nfeeds:\n  - { path: /rss.xml, kind: blog }\n")
    rss = (
        "<rss><channel><link>https://example.com/</link>"
        "<item><link>https://example.com/blog/a/</link></item>"
        "<item><link>https://elsewhere.test/b/</link></item></channel></rss>"
    )
    monkeypatch.setattr(ingest.fetch, "get", lambda url, refresh=False: rss)
    assert stamp.expected_sources(str(cfg)) == {"https://example.com/blog/a"}

    monkeypatch.setattr(ingest.fetch, "get", lambda url, refresh=False: "not xml <")
    assert stamp.expected_sources(str(cfg)) == {"https://example.com/rss.xml"}
