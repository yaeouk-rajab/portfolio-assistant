"""One function, several providers.

Gemini, Groq, OpenRouter and Ollama all expose an OpenAI-compatible
`/chat/completions` endpoint, so they share one code path. Anthropic uses its SDK.
Set RAG_LLM_PROVIDER, RAG_MODEL (optional) and the provider's key env var.
"""
import json
import os
from collections.abc import Iterator

import httpx

from .config import settings

# provider -> (base_url, api-key env var, default model)
OPENAI_COMPAT = {
    "gemini": ("https://generativelanguage.googleapis.com/v1beta/openai", "GEMINI_API_KEY", "gemini-3.5-flash-lite"),
    "groq": ("https://api.groq.com/openai/v1", "GROQ_API_KEY", "llama-3.3-70b-versatile"),
    "openrouter": ("https://openrouter.ai/api/v1", "OPENROUTER_API_KEY", "meta-llama/llama-3.3-70b-instruct:free"),
    "ollama": ("http://localhost:11434/v1", "OLLAMA_API_KEY", "llama3.1"),
}
ANTHROPIC_DEFAULT = "claude-sonnet-5-5"
MAX_TOKENS = 500


class LLMError(RuntimeError):
    def __init__(self, message: str, status: int | None = None):
        super().__init__(message)
        self.status = status


def _openai_compat(provider: str, system: str, user: str, max_tokens: int = MAX_TOKENS, temperature: float = 0.2, model: str | None = None) -> tuple[str, dict]:
    base, key_env, default_model = OPENAI_COMPAT[provider]
    key = os.getenv(key_env) or ("ollama" if provider == "ollama" else "")
    if not key:
        raise LLMError(f"{key_env} is not set")
    r = httpx.post(
        f"{base}/chat/completions",
        headers={"Authorization": f"Bearer {key}"},
        json={
            "model": default_model if model == "" else (model or settings.model or default_model),
            "max_tokens": max_tokens,
            "temperature": temperature,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        },
        timeout=60,
    )
    if r.status_code != 200:
        raise LLMError(f"{provider} returned {r.status_code}: {r.text[:200]}", r.status_code)
    data = r.json()
    usage = data.get("usage") or {}
    return data["choices"][0]["message"]["content"], {
        "input_tokens": usage.get("prompt_tokens"),
        "output_tokens": usage.get("completion_tokens"),
    }


def _anthropic(system: str, user: str, max_tokens: int = MAX_TOKENS, temperature: float = 0.2, model: str | None = None) -> tuple[str, dict]:
    import anthropic

    resp = anthropic.Anthropic().messages.create(
        model=ANTHROPIC_DEFAULT if model == "" else (model or settings.model or ANTHROPIC_DEFAULT),
        max_tokens=max_tokens,
        temperature=temperature,
        system=system,
        messages=[{"role": "user", "content": user}],
    )
    return resp.content[0].text, {"input_tokens": resp.usage.input_tokens, "output_tokens": resp.usage.output_tokens}


def complete(system: str, user: str, max_tokens: int = MAX_TOKENS, temperature: float = 0.2, provider: str | None = None, model: str | None = None) -> tuple[str, dict]:
    """`provider`/`model` override the settings for one call (used by the eval judges).

    model=None uses RAG_MODEL; model="" uses the provider's default (so a different provider is not sent RAG_MODEL).
    """
    provider = provider or settings.llm_provider
    if provider == "anthropic":
        return _anthropic(system, user, max_tokens, temperature, model)
    if provider in OPENAI_COMPAT:
        return _openai_compat(provider, system, user, max_tokens, temperature, model)
    raise LLMError(f"unknown provider {provider!r}; choose one of {['anthropic', *OPENAI_COMPAT]}")


def _openai_stream(provider: str, system: str, user: str) -> Iterator[str]:
    base, key_env, default_model = OPENAI_COMPAT[provider]
    key = os.getenv(key_env) or ("ollama" if provider == "ollama" else "")
    if not key:
        raise LLMError(f"{key_env} is not set")
    body = {
        "model": settings.model or default_model,
        "max_tokens": MAX_TOKENS,
        "temperature": 0.2,
        "stream": True,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
    }
    with httpx.stream("POST", f"{base}/chat/completions", headers={"Authorization": f"Bearer {key}"}, json=body, timeout=60) as r:
        if r.status_code != 200:
            r.read()
            raise LLMError(f"{provider} returned {r.status_code}: {r.text[:200]}", r.status_code)
        for line in r.iter_lines():
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                return
            choices = json.loads(payload).get("choices") or []
            if choices and (piece := choices[0].get("delta", {}).get("content")):
                yield piece


def _anthropic_stream(system: str, user: str) -> Iterator[str]:
    import anthropic

    with anthropic.Anthropic().messages.stream(
        model=settings.model or ANTHROPIC_DEFAULT,
        max_tokens=MAX_TOKENS,
        system=system,
        messages=[{"role": "user", "content": user}],
    ) as stream:
        yield from stream.text_stream


def stream(system: str, user: str) -> Iterator[str]:
    """Yield the answer in pieces as the model produces it."""
    provider = settings.llm_provider
    if provider == "anthropic":
        return _anthropic_stream(system, user)
    if provider in OPENAI_COMPAT:
        return _openai_stream(provider, system, user)
    raise LLMError(f"unknown provider {provider!r}")
