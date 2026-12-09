from ragshowcase.fetch import html_to_text
from ragshowcase.generate import SYSTEM, build_prompt
from ragshowcase.redact import redact
from ragshowcase.store import Chunk


def test_redacts_email_and_phone():
    out = redact("Mail a.b@example.com or call +1 555 123 4567 today")
    assert "example.com" not in out and "555" not in out
    assert "today" in out


def test_redact_keeps_normal_numbers():
    assert redact("Covers 12 projects, 1000+ users, 2021 to 2023") == "Covers 12 projects, 1000+ users, 2021 to 2023"


def test_html_to_text_skips_nav_and_scripts():
    html = "<html><title>T | x</title><nav>MENU</nav><script>var a=1</script><main><h1>Hi</h1><p>Body text</p></main></html>"
    title, text = html_to_text(html)
    assert title == "T | x"
    assert "MENU" not in text and "var a" not in text
    assert "Hi" in text and "Body text" in text


def test_prompt_numbers_sources_and_system_is_third_person():
    c = Chunk("t", "s", 0, url="https://x/y", title="Y")
    prompt = build_prompt("q?", [(c, 0.9)])
    assert "[1] Y (https://x/y)" in prompt and "q?" in prompt
    assert "third person" in SYSTEM


def test_hash_backend_ranks_lexically_similar_text_first():
    import numpy as np

    from ragshowcase import embeddings

    docs = ["postgres row level security tenant isolation", "flutter mobile app on google play"]
    vecs = embeddings._hash(docs + ["how is tenant isolation done in postgres"])
    vecs = vecs / np.linalg.norm(vecs, axis=1, keepdims=True)
    assert vecs[2] @ vecs[0] > vecs[2] @ vecs[1]


def test_openai_compat_parses_response(monkeypatch):
    import httpx

    from ragshowcase import llm

    seen = {}

    def fake_post(url, headers, json, timeout):
        seen.update(url=url, auth=headers["Authorization"], model=json["model"])
        body = {"choices": [{"message": {"content": "hi"}}], "usage": {"prompt_tokens": 3, "completion_tokens": 1}}
        return httpx.Response(200, json=body)

    monkeypatch.setenv("GEMINI_API_KEY", "k")
    monkeypatch.setattr(llm.httpx, "post", fake_post)
    text, usage = llm._openai_compat("gemini", "sys", "user")
    assert text == "hi" and usage == {"input_tokens": 3, "output_tokens": 1}
    assert seen["url"].endswith("/chat/completions") and seen["auth"] == "Bearer k"


def test_missing_key_and_http_error_raise(monkeypatch):
    import httpx
    import pytest

    from ragshowcase import llm

    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with pytest.raises(llm.LLMError):
        llm._openai_compat("groq", "s", "u")
    monkeypatch.setenv("GROQ_API_KEY", "k")
    monkeypatch.setattr(llm.httpx, "post", lambda *a, **k: httpx.Response(429, text="slow down"))
    with pytest.raises(llm.LLMError, match="429"):
        llm._openai_compat("groq", "s", "u")


import pytest


@pytest.mark.parametrize("phone", ["+44 20 7946 0958", "+1 555 123 4567", "(555) 123-4567", "07700900123", "012 345 6789"])
def test_phone_formats_are_redacted(phone):
    assert "[contact details removed]" in redact(f"call {phone} now")


@pytest.mark.parametrize("keep", ["2026-11-05", "published 2026-12-08 by me", "ports 8011/3002/5434/6381/9000", "1000+ users", "Apr 2021 - Feb 2023", "v3.12.4.5"])
def test_dates_ports_and_counts_survive(keep):
    assert redact(keep) == keep


def test_html_to_text_ignores_marked_widget_even_when_nested():
    html = (
        "<main><p>Real content</p></main>"
        "<div data-rag-ignore><button>ask-ai</button><div><p>Try a question: secret widget text</p></div>"
        "<template><div>template text</div></template></div>"
        "<p>After the widget</p>"
    )
    _, text = html_to_text(html)
    assert "Real content" in text and "After the widget" in text
    assert "ask-ai" not in text and "widget text" not in text and "template text" not in text
