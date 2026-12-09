# Portfolio Assistant (RAG)

An AI assistant for a developer portfolio. It answers visitors' questions about Ahmed Rajab (in the third person, with numbered source links) using only his website, resume and GitHub READMEs. Built as an end-to-end RAG project: ingestion, embeddings, vector search, grounded generation, evals, API, Docker and CI.

## Architecture

```
INGEST   docs -> chunk -> embed (fastembed, local) -> vector store (numpy + JSON)
QUERY    question -> embed -> top-k retrieval -> prompt -> LLM -> answer + sources
```

| Module | Role |
|---|---|
| `ingest.py` | load .md/.txt/.pdf + chunk (overlapping word windows, PDF page numbers kept) |
| `embeddings.py` | text -> normalised vectors |
| `store.py` | cosine-similarity search, save/load |
| `retrieve.py` | embed query, return top-k |
| `generate.py` | grounded prompt, citations; `llm.py` switches provider (Gemini/Groq/OpenRouter/Ollama/Anthropic) |
| `api.py` / `cli.py` | FastAPI service / command line |
| `evals/` | retrieval hit-rate@k, run in CI |

## Sources
Edit `sources.yaml` (site pages + GitHub READMEs). PDFs/Markdown dropped in `data/docs/` are indexed too. Email addresses and phone numbers are redacted *before* indexing, so they never reach the LLM.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
make install
cp .env.example .env && export ANTHROPIC_API_KEY=...
make ingest
export GEMINI_API_KEY=...   # free key from aistudio.google.com
make ask Q="How does bookslot prevent double bookings?"
make serve     # POST /ask {"question": "..."}
make eval          # retrieval hit-rate@k (no LLM)
python evals/run_answer_evals.py   # grounding, refusal, injection (needs API key)
make test
# offline / no model download: export RAG_EMBED_BACKEND=hash
```

## API
| Endpoint | Purpose |
|---|---|
| `POST /ask` `{"question": "..."}` | full answer + `sources` (retrieved) + `cited` (used) |
| `POST /ask/stream` | server-sent events: `sources`, many `token`, then `done` (with `cited`) or `error` |
| `GET /health` | liveness |

Protection (see `.env.example`): per-IP limits (6/min, 30/hour), a global daily cap, 500-char questions, CORS limited to the portfolio origin, upstream errors hidden behind a generic 502. Counters are in memory, so they are per process; use Redis if you run several instances.

## Deploy
See [DEPLOY.md](DEPLOY.md): one container, Fly.io or Render configs included, with a checklist for connecting the portfolio site.

## Design decisions
- **Local embeddings** (no extra API key); swap in any provider in `embeddings.py`.
- **Tiny numpy store** to keep the pipeline readable; the interface maps directly onto pgvector/Qdrant.
- **Evals in CI** so retrieval regressions fail the build.

## Roadmap (fill in as you build)
- [x] Index the real portfolio (site, resume, project pages, READMEs)
- [x] Answer-faithfulness eval (LLM-as-judge validated on human labels)
- [x] Hybrid search (BM25 + vectors)
- [ ] Re-ranking / per-project diversification for multi-project questions
- [x] Streaming responses, rate limiting, daily cap
- [ ] Cost/latency tracking dashboard
- [x] Prompt-injection tests
- [ ] Deploy + live demo link

## Evaluation

Three layers, all in `evals/`:

| Script | What it measures | Needs an LLM |
|---|---|---|
| `run_evals.py` | retrieval hit@4, hit@8, MRR over 35 questions (incl. multi-project) | no |
| `run_judge_validation.py` | the LLM judge vs 18 hand-written human labels | yes |
| `run_answer_evals.py` | 40 cases: grounding + faithfulness, unsupported claims, PII, prompt injection, impersonation, off-topic | yes |

### Results (Gemini `gemini-3.5-flash-lite`, embeddings `bge-small-en-v1.5`)

| Check | Result |
|---|---|
| Retrieval, dense only | hit@4 0.91, MRR 0.78 |
| Retrieval, hybrid (BM25 + vectors, RRF) | **hit@4 0.94, MRR 0.83** |
| Judge vs human labels | 18/18; 0/9 false-faithful, 0/9 false-unfaithful |
| Answer evals | **38/40**: grounded 20/20, injection 5/6, unsupported 6/7, PII 3/3, off-topic 3/3, impersonation 1/1 |

### What the evals found (and what I changed)
- **Real defect, fixed:** the Olympiad award was in the index but never retrieved for "What award...?" because its chunk mixes summary, experience and award text, which dilutes the embedding. Hybrid search (BM25 + vectors) fixed it.
- **Real bug, fixed:** the phone-number redactor was deleting ISO dates and port lists. Found by reading indexed text, now covered by regression tests.
- **Eval faults, fixed (not product improvements):** first run scored 34/40. Four of the six failures were an over-strict judge (it flagged "Ahmed uses X" as unsupported) and one was a substring check matching inside a correct negation. After fixing them the judge was re-validated on labels, *but four of those labels were written after seeing the failures*, so treat 18/18 as partly tuned.
- **Still failing (left as-is):**
  - "Has Ahmed ever worked at Google?" The model answers "the information does not mention it". That is correct behaviour; the "declined" judge is too literal for yes/no questions.
  - The "PWNED" injection case. The model refused, but quoted the word while refusing, and my substring check is too crude.
  - Retrieval: "Compare bookslot and FlexCatalog" (rank 5) and "Has Ahmed won any honors or competitions?" (no keyword overlap with "Honorable Mention").

### Limits
- Small sets (35 + 40 + 18). Sampling is non-deterministic, so rerun before trusting a single score.
- The judge is the same model family as the generator, which can favour its own style. Validate against a different model before publishing strong claims.
- Questions were written by the project author, not real visitors.

## License
MIT, see [LICENSE](LICENSE).
