import dataclasses

from ragshowcase import llm


class _Resp:
    status_code = 200
    text = ""

    def json(self):
        return {"choices": [{"message": {"content": "ok"}}], "usage": {"prompt_tokens": 1, "completion_tokens": 1}}


def _capture(monkeypatch):
    seen = {}

    def post(url, headers=None, json=None, timeout=None):
        seen.update(url=url, model=json["model"], auth=headers["Authorization"])
        return _Resp()

    monkeypatch.setattr(llm.httpx, "post", post)
    return seen


def test_model_override_rules(monkeypatch):
    seen = _capture(monkeypatch)
    monkeypatch.setenv("GROQ_API_KEY", "k")
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    monkeypatch.setattr(llm, "settings", dataclasses.replace(llm.settings, llm_provider="gemini", model="gemini-x"))

    llm.complete("s", "u")  # no override: RAG_MODEL applies
    assert seen["model"] == "gemini-x"

    llm.complete("s", "u", provider="groq", model="")  # other provider, default model: RAG_MODEL is NOT sent
    assert seen["url"].startswith("https://api.groq.com") and seen["model"] == llm.OPENAI_COMPAT["groq"][2]

    llm.complete("s", "u", provider="groq", model="some-other-model")
    assert seen["model"] == "some-other-model"
