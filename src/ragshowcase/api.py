import json
import logging
import time

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field, field_validator

from .config import settings
from .generate import answer, answer_stream, cited
from .limits import Guard, Limited
from .llm import LLMError

log = logging.getLogger("ragshowcase")
app = FastAPI(title="Portfolio Assistant", docs_url=None, redoc_url=None)
app.add_middleware(
    CORSMiddleware,
    allow_origins=list(settings.allowed_origins),
    allow_methods=["GET", "POST"],
    allow_headers=["content-type"],
    expose_headers=["Retry-After"],  # browsers hide it from cross-origin JS unless exposed
)
guard = Guard(settings.rate_per_minute, settings.rate_per_hour, settings.daily_cap)
BUSY = "The AI service is unavailable right now. Please try again shortly."


class Ask(BaseModel):
    question: str = Field(max_length=settings.max_question_chars)

    @field_validator("question")
    @classmethod
    def not_blank(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("question must not be empty")
        return v


def client_ip(request: Request) -> str:
    # Only trust X-Forwarded-For behind a proxy you control, or clients can spoof it.
    if settings.trust_proxy and (fwd := request.headers.get("x-forwarded-for")):
        return fwd.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


@app.exception_handler(Limited)
async def limited_handler(_: Request, exc: Limited):
    return JSONResponse({"detail": exc.message}, status_code=exc.status, headers={"Retry-After": str(exc.retry_after)})


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/ask")
def ask(body: Ask, request: Request):
    guard.check(client_ip(request))
    t0 = time.monotonic()
    try:
        result = answer(body.question)
    except FileNotFoundError as e:
        raise HTTPException(status_code=503, detail=str(e)) from e
    except LLMError as e:
        log.warning("llm error: %s", e)
        raise HTTPException(status_code=502, detail=BUSY) from e
    result["cited"] = cited(result["answer"], result["sources"])
    log.info("ask ok %.2fs usage=%s", time.monotonic() - t0, result.get("usage"))
    return result


def _sse(event: str, data) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


@app.post("/ask/stream")
def ask_stream(body: Ask, request: Request):
    """Server-sent events: `sources`, many `token`, then `done` (or `error`)."""
    guard.check(client_ip(request))

    def events():
        t0 = time.monotonic()
        try:
            for ev in answer_stream(body.question):
                yield _sse(ev["event"], ev["data"])
            log.info("stream ok %.2fs", time.monotonic() - t0)
        except (LLMError, FileNotFoundError) as e:
            log.warning("stream error: %s", e)
            yield _sse("error", {"detail": BUSY})

    return StreamingResponse(events(), media_type="text/event-stream", headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})
