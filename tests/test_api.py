import pytest
from fastapi.testclient import TestClient

from ragshowcase import api, limits
from ragshowcase.llm import LLMError


class Clock:
    t = 0.0

    def __call__(self):
        return self.t


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(api, "guard", limits.Guard(3, 100, 1000))
    monkeypatch.setattr(api, "answer", lambda q: {"answer": f"echo {q} [1]", "sources": [{"n": 1}, {"n": 2}], "usage": {}})
    return TestClient(api.app)


def test_ask_returns_only_cited_sources(client):
    r = client.post("/ask", json={"question": "hi"})
    assert r.status_code == 200 and r.json()["cited"] == [{"n": 1}]


def test_rate_limit_per_ip_returns_429_with_retry_after(client):
    for _ in range(3):
        assert client.post("/ask", json={"question": "x"}).status_code == 200
    r = client.post("/ask", json={"question": "x"})
    assert r.status_code == 429 and int(r.headers["retry-after"]) >= 1


def test_daily_cap_returns_503(monkeypatch, client):
    monkeypatch.setattr(api, "guard", limits.Guard(100, 100, 2))
    codes = [client.post("/ask", json={"question": "x"}).status_code for _ in range(3)]
    assert codes == [200, 200, 503]


@pytest.mark.parametrize("q", ["", "   ", "x" * 501])
def test_bad_questions_rejected_before_llm(client, q):
    assert client.post("/ask", json={"question": q}).status_code == 422


def test_llm_failure_is_502_without_leaking_details(monkeypatch, client):
    def boom(q):
        raise LLMError("secret upstream detail")

    monkeypatch.setattr(api, "answer", boom)
    r = client.post("/ask", json={"question": "x"})
    assert r.status_code == 502 and "secret" not in r.text


def test_stream_sends_sources_tokens_done(monkeypatch, client):
    def fake(q):
        yield {"event": "sources", "data": [{"n": 1}]}
        yield {"event": "token", "data": "Hel"}
        yield {"event": "token", "data": "lo"}
        yield {"event": "done", "data": {"cited": []}}

    monkeypatch.setattr(api, "answer_stream", fake)
    r = client.post("/ask/stream", json={"question": "x"})
    assert r.headers["content-type"].startswith("text/event-stream")
    assert r.text.index("event: sources") < r.text.index("event: token") < r.text.index("event: done")


def test_stream_error_becomes_event(monkeypatch, client):
    def fake(q):
        raise LLMError("x")
        yield

    monkeypatch.setattr(api, "answer_stream", fake)
    assert "event: error" in client.post("/ask/stream", json={"question": "x"}).text


def test_cors_only_for_allowed_origin(client):
    ok = client.options("/ask", headers={"Origin": "https://ahmed-rajab-developer.com", "Access-Control-Request-Method": "POST"})
    bad = client.options("/ask", headers={"Origin": "https://evil.example", "Access-Control-Request-Method": "POST"})
    assert ok.headers.get("access-control-allow-origin") == "https://ahmed-rajab-developer.com"
    assert "access-control-allow-origin" not in bad.headers


def test_sliding_window_expires_and_tracks_ips_separately():
    clock = Clock()
    w = limits.SlidingWindow(2, 60, clock)
    assert w.check("a") == 0 and w.check("a") == 0 and w.check("a") > 0
    assert w.check("b") == 0
    clock.t = 61
    assert w.check("a") == 0


def _req(headers):
    from types import SimpleNamespace

    return SimpleNamespace(headers=headers, client=SimpleNamespace(host="5.5.5.5"))


def _cfg(monkeypatch, **kw):
    from dataclasses import replace

    monkeypatch.setattr(api, "settings", replace(api.settings, **kw))


def test_proxy_headers_ignored_unless_trusted(monkeypatch):
    _cfg(monkeypatch, trust_proxy=False, client_ip_header="CF-Connecting-IP")
    assert api.client_ip(_req({"cf-connecting-ip": "9.9.9.9", "x-forwarded-for": "8.8.8.8"})) == "5.5.5.5"


def test_platform_header_wins_and_spoofed_forwarded_for_is_ignored(monkeypatch):
    _cfg(monkeypatch, trust_proxy=True, client_ip_header="CF-Connecting-IP")
    spoof = {"cf-connecting-ip": "203.0.113.9", "x-forwarded-for": "1.2.3.4, 203.0.113.9"}
    assert api.client_ip(_req(spoof)) == "203.0.113.9"
    assert api.client_ip(_req({**spoof, "x-forwarded-for": "6.6.6.6, 203.0.113.9"})) == "203.0.113.9"  # rotating the fake changes nothing


def test_forwarded_for_fallback_uses_the_rightmost_hop_not_the_leftmost(monkeypatch):
    _cfg(monkeypatch, trust_proxy=True, client_ip_header="", proxy_hops=1)
    assert api.client_ip(_req({"x-forwarded-for": "1.2.3.4, 7.7.7.7"})) == "7.7.7.7"  # leftmost is attacker-controlled
    _cfg(monkeypatch, trust_proxy=True, client_ip_header="", proxy_hops=2)
    assert api.client_ip(_req({"x-forwarded-for": "1.2.3.4, 7.7.7.7, 10.0.0.1"})) == "7.7.7.7"
    assert api.client_ip(_req({"x-forwarded-for": "7.7.7.7"})) == "7.7.7.7"  # fewer hops than expected: still the last, not index error


def test_no_headers_falls_back_to_peer_address(monkeypatch):
    _cfg(monkeypatch, trust_proxy=True, client_ip_header="CF-Connecting-IP")
    assert api.client_ip(_req({})) == "5.5.5.5"


def test_retry_after_is_exposed_to_browsers_on_cors_429(monkeypatch):
    monkeypatch.setattr(api, "guard", limits.Guard(1, 100, 1000))
    monkeypatch.setattr(api, "answer", lambda q: {"answer": "x", "sources": [], "usage": {}})
    c = TestClient(api.app)
    h = {"Origin": "https://ahmed-rajab-developer.com"}
    c.post("/ask", json={"question": "x"}, headers=h)
    r = c.post("/ask", json={"question": "x"}, headers=h)
    assert r.status_code == 429
    assert "retry-after" in r.headers["access-control-expose-headers"].lower()


def test_startup_warms_up_retrieval_and_survives_a_missing_index(monkeypatch):
    calls = []
    monkeypatch.setattr(api, "retrieve", lambda q, k=None: calls.append(q) or [])
    with TestClient(api.app):
        pass
    assert calls == ["warm up"]

    def no_index(q, k=None):
        raise FileNotFoundError("No index")

    monkeypatch.setattr(api, "retrieve", no_index)
    with TestClient(api.app) as c:  # must not crash on startup
        assert c.get("/health").json() == {"status": "ok"}
