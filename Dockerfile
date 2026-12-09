# Portfolio assistant API. The search index and the embedding model are baked into
# the image at build time, so a cold start only has to load them (no downloads).
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    FASTEMBED_CACHE_PATH=/app/.fastembed \
    RAG_INDEX_DIR=/app/index \
    RAG_CACHE_DIR=/app/.cache

WORKDIR /app

# Dependencies first so this layer is cached when only sources/data change.
COPY pyproject.toml ./
COPY src ./src
RUN pip install .

# Build the index: fetches the pages/READMEs listed in sources.yaml, downloads the
# embedding model into FASTEMBED_CACHE_PATH, and writes /app/index.
# Needs outbound network access at BUILD time (hosts allow this by default).
COPY sources.yaml ./
# index-stamp.txt holds a hash of the fetched content (see .github/workflows/index-stamp.yml).
# Copying it in before the ingest step means a changed hash invalidates this layer, so the
# image is rebuilt with fresh pages even though no code changed.
COPY index-stamp.txt ./
COPY data ./data
RUN rag ingest --refresh && rm -rf /app/.cache

RUN useradd --create-home --uid 10001 app && chown -R app:app /app
USER app

EXPOSE 8080
# Hosts like Render inject $PORT; Fly uses internal_port 8080.
CMD ["sh", "-c", "exec uvicorn ragshowcase.api:app --host 0.0.0.0 --port ${PORT:-8080}"]
