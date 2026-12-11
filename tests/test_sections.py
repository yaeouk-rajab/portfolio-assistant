"""Section-aware chunking: split on headings, pack short neighbours, keep headings in the chunk."""
from dataclasses import replace

from ragshowcase import ingest
from ragshowcase.fetch import html_to_text
from ragshowcase.generate import cited

RESUME = (
    "Download PDF\n## Summary\nDeveloper working across web and mobile.\n"
    "## Education\nIT student, Example University (2026)\n## Award\nHonorable Mention, Olympiad 2014.\n"
)


def test_html_headings_become_marked_lines():
    _, text = html_to_text("<html><body><h1>Top</h1><p>intro</p><h2>Award</h2><p>Prize.</p></body></html>")
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    assert "## Top" in lines and "## Award" in lines
    assert lines.index("## Award") < lines.index("Prize.")


def test_split_sections_pairs_headings_with_their_bodies():
    sections = ingest.split_sections(RESUME)
    assert sections[0] == ("", "Download PDF")
    assert ("Award", "Honorable Mention, Olympiad 2014.") in sections
    assert [h for h, _ in sections] == ["", "Summary", "Education", "Award"]


def test_split_sections_ignores_headings_in_code_fences_and_empty_sections():
    md = "# Title\nintro\n```bash\n# not a heading\nls\n```\n## Empty\n## Real\nbody\n"
    assert ingest.split_sections(md) == [("Title", "intro ```bash # not a heading ls ```"), ("Real", "body")]


def test_text_without_headings_is_one_section():
    assert ingest.split_sections("just some words\nover two lines") == [("", "just some words over two lines")]


def test_pack_sections_merges_neighbours_up_to_the_limit_and_keeps_boundaries():
    secs = [("A", "one two three"), ("B", "four five"), ("C", " ".join(["w"] * 10))]
    assert ingest.pack_sections(secs, 0) == secs  # 0 disables merging
    packed = ingest.pack_sections(secs, 6)
    assert packed == [("A, B", "one two three four five"), ("C", " ".join(["w"] * 10))]  # C alone: over the limit
    assert ingest.pack_sections([("A", "x y"), ("", "z")], 10) == [("A", "x y z")]  # empty headings are dropped


def test_to_chunks_keeps_a_short_section_out_of_a_long_neighbour(monkeypatch):
    monkeypatch.setattr(ingest, "settings", replace(ingest.settings, pack_words=30))
    long_body = " ".join(["filler"] * 60)
    text = f"## Skills\n{long_body}\n## Award\nHonorable Mention, Olympiad 2014.\n"
    chunks = ingest._to_chunks(text, "s", "page", url="u", title="Resume")
    award = [c for c in chunks if "Honorable" in c.text]
    assert len(award) == 1 and award[0].text.startswith("Resume / Award: ") and "filler" not in award[0].text
    assert [c.chunk_id for c in chunks] == list(range(len(chunks)))  # ids stay sequential


def test_citations_accept_single_adjacent_and_comma_forms():
    sources = [{"n": i} for i in range(1, 6)]
    pick = lambda t: [s["n"] for s in cited(t, sources)]
    assert pick("A [2].") == [2]
    assert pick("A [1][3].") == [1, 3]
    assert pick("A [2, 3, 4].") == [2, 3, 4]
    assert pick("A [2,5] and [1].") == [1, 2, 5]
    assert pick("No citation, array[0] is not one.") == []
