import pytest

from ragshowcase.ingest import chunk_text


def test_chunks_overlap_and_cover_text():
    text = " ".join(f"w{i}" for i in range(100))
    chunks = chunk_text(text, size=30, overlap=10)
    assert chunks[0].split()[-10:] == chunks[1].split()[:10]
    assert chunks[-1].endswith("w99")


def test_short_text_single_chunk():
    assert chunk_text("hello world", size=30, overlap=10) == ["hello world"]


def test_bad_overlap():
    with pytest.raises(ValueError):
        chunk_text("a b c", size=5, overlap=5)


def test_load_local_reads_text_files(tmp_path):
    from ragshowcase.ingest import load_local

    (tmp_path / "a.txt").write_text("hello world")
    (tmp_path / "ignore.docx").write_text("nope")
    chunks = load_local(str(tmp_path))
    assert [(c.source, c.page) for c in chunks] == [("a.txt", None)]
