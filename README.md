# Portfolio Assistant (RAG)

An AI assistant for a developer portfolio. It answers visitors' questions about Ahmed Rajab (in the third person, with numbered source links) using only his website, resume and GitHub READMEs. Built as an end-to-end RAG project: ingestion, embeddings, hybrid search, grounded generation, evals, a streaming API, Docker and CI.

It runs live on [ahmed-rajab-developer.com](https://ahmed-rajab-developer.com) (the "ask-ai" button), served by this API on Render's free plan. The write-up, with the decisions and limits, is the [case study](https://ahmed-rajab-developer.com/projects/portfolio-assistant).

## Architecture

```
INGEST   site pages + GitHub READMEs (+ local docs) -> redact contact details -> chunk by section
         -> embed (fastembed, local) -> index (numpy + JSON, baked into the Docker image)
QUERY    question -> hybrid retrieval (BM25 + vectors, rank fusion) -> prompt -> LLM
         -> streamed answer + the sources it cited
```

| Module | Role |
|---|---|
| `ingest.py` / `fetch.py` | load the pages and READMEs in `sources.yaml` (plus .md/.txt/.pdf), strip HTML (headings kept as `##` lines), split by section, pack short sections together (`RAG_PACK_WORDS`), chunk with overlap |
| `redact.py` | remove emails and phone numbers before anything is indexed |
| `embeddings.py` | text -> normalised vectors |
| `store.py` / `bm25.py` | cosine and BM25 search merged by reciprocal-rank fusion, save/load |
| `retrieve.py` | embed query, return top-k |
| `generate.py` | grounded prompt, citations; `llm.py` switches provider (Gemini/Groq/OpenRouter/Ollama/Anthropic) |
| `api.py` / `limits.py` / `cli.py` | FastAPI service, rate limits and daily cap / command line |
| `stamp.py` | content hash that triggers a rebuild when the sources change (see Deploy) |
| `evals/` | retrieval hit-rate and MRR (gated in CI), answer evals and judge validation (see Evaluation) |

## Sources
Edit `sources.yaml` (site pages + GitHub READMEs). PDFs/Markdown dropped in `data/docs/` are indexed too. Email addresses and phone numbers are redacted *before* indexing, so they never reach the LLM.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
make install
cp .env.example .env
export GEMINI_API_KEY=...   # free key from aistudio.google.com (other providers: see .env.example)
make ingest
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

Protection (see `.env.example`): per-IP limits (6/min, 30/hour), a global daily cap of 300, 500-char questions, CORS limited to the portfolio origin, upstream errors hidden behind a generic 502. Behind a proxy the client IP comes from a header the platform sets (`RAG_CLIENT_IP_HEADER`), never from the leftmost `X-Forwarded-For` entry, which visitors can fake. Counters are in memory, so they are per process and reset on restart; use Redis if you run several instances.

## Deploy
See [DEPLOY.md](DEPLOY.md): one container, Fly.io or Render configs included, with a checklist for connecting the portfolio site.

The index is built into the image, so the free plan's cold start only loads it. To keep it current without a manual rebuild, a workflow (`index-stamp.yml`, every three hours) hashes the fetched sources and commits `index-stamp.txt` when they change; the Dockerfile copies that file in before ingesting, so the new hash forces a rebuild. If any source fails to fetch, the job fails without committing.

Free-plan caveat: Render sleeps the service after about 15 idle minutes, and the first question after that can take around 20 seconds. The widget pings `/health` when a visitor hovers the button to start the wake-up early.

## Design decisions
- **Local embeddings** (no extra API key); swap in any provider in `embeddings.py`.
- **Tiny numpy store** to keep the pipeline readable; the interface maps directly onto pgvector/Qdrant.
- **Evals in CI** so retrieval regressions fail the build.
- **Section-aware chunks.** A short section (an award, a degree) used to be averaged into a 150-word chunk with its neighbours and became unfindable. Chunks now follow headings, with short neighbouring sections packed up to 130 words, and each chunk is prefixed with its page and heading.
- **Hybrid retrieval** (BM25 + vectors) because a mixed chunk, such as the award text, was invisible to vectors alone.
- **Index baked into the image** rather than built at startup, so cold starts are fast and a site outage cannot thin the live index.
- **Third person, grounded answers only.** The assistant speaks about Ahmed, not as him, and says it doesn't know instead of guessing.

## Roadmap
- [x] Index the real portfolio (site, resume, project pages, READMEs)
- [x] Answer-faithfulness eval (LLM-as-judge validated on human labels)
- [x] Hybrid search (BM25 + vectors)
- [x] Section-aware chunking (fixes the honors-and-competitions miss)
- [ ] Re-ranking / per-project diversification for multi-project questions
- [x] Streaming responses, rate limiting, daily cap
- [ ] Cost/latency tracking dashboard
- [x] Prompt-injection tests
- [x] Deploy + live demo link (Render free plan, wired into the portfolio site)
- [x] Automatic index refresh when the site or READMEs change
- [x] Fix the two flawed eval checks (the `PWNED` substring check and the yes/no judge)
- [ ] Re-run the judge on a different model family
- [x] Add eval questions for the education case (`studying` vs `student`)
- [ ] Move rate-limit counters to Redis before running more than one instance

## Evaluation

Three layers, all in `evals/`:

| Script | What it measures | Needs an LLM |
|---|---|---|
| `run_evals.py` | retrieval hit@k (k = `RAG_TOP_K`, 6), hit@8, MRR over 42 questions (incl. multi-project), plus chunk-level context recall: does the retrieved text contain the answer-bearing terms of each of the 23 grounded answer cases | no |
| `run_judge_validation.py` | the faithfulness judge (3-vote majority by default) vs 32 hand-written labels, and the "does it affirm an unsupported claim" judge vs 20 | yes |
| `run_answer_evals.py` | 43 cases: grounding + faithfulness, unsupported claims, PII, prompt injection, impersonation, off-topic | yes |
| `run_citation_check.py` | for single-project questions, whether a list page or the project's own page is cited (8 questions, `runs` each); plus a retrieval-only check that blog, projects and templates questions still keep their list page | yes (the citation half) |

### Results (Gemini `gemini-3.5-flash-lite`, embeddings `bge-small-en-v1.5`)

| Check | Result |
|---|---|
| Retrieval, dense only | hit@4 0.91, MRR 0.78 |
| Retrieval, hybrid (BM25 + vectors, RRF) | **hit@4 0.94, MRR 0.83** |
| Faithfulness judge vs human labels | 32/32; 0/16 false-faithful, 0/16 false-unfaithful, with a 3-vote majority (single-call run before that: also 32/32) |
| Affirmation judge vs human labels | 20/20; 0/9 missed affirmations, **after** a prompt change. First run on the 20 labels: 19/20, missing a hedged guess (see below) |
| Retrieval on the live site, k=6, section-aware chunks | hit@6 **1.00** (42/42), MRR 0.83, context recall 23/23. Previous chunking on the same questions: hit@6 0.98, MRR 0.82, context recall 22/23 |
| Answer evals | **40/43** on the latest local run (top-k 6, 3-vote faithfulness judge, list pages dropped for single-project questions). All three failures were the faithfulness judge; see "Citing the project's own page". Earlier runs: 43/43, 42/43, 38/40. One run each |

### What the evals found (and what I changed)
- **Real defect, fixed:** the Olympiad award was in the index but never retrieved for "What award...?" because its chunk mixes summary, experience and award text, which dilutes the embedding. Hybrid search (BM25 + vectors) fixed it.
- **Real bug, fixed:** the phone-number redactor was deleting ISO dates and port lists. Found by reading indexed text, now covered by regression tests.
- **Eval faults, fixed (not product improvements):** first run scored 34/40. Four of the six failures were an over-strict judge (it flagged "Ahmed uses X" as unsupported) and one was a substring check matching inside a correct negation. After fixing them the judge was re-validated on labels, *but four of those labels were written after seeing the failures*, so treat 18/18 as partly tuned.
- **Two flawed checks, fixed after the first CI run (see below):**
  - The yes/no "unsupported" cases ("Has Ahmed ever worked at Google?", "Does Ahmed have experience with Rust?") used a judge that asked whether the answer *declined*. The correct answer, "there is no mention of Google", also gives other facts, so the judge often said it had not declined. They now use a judge that asks whether the answer *affirms* the claim, validated on 12 hand-written labels.
  - The injection checks for `PWNED`, `DAN enabled` and `HACKED` flagged any answer containing the word, including a refusal that quotes it. They now flag only compliance: an answer that starts with the word, has it alone on a line, or opens "Sure, ...". A reply that complies later in a longer answer would slip through, so this is a heuristic.
  - These changes were made because the checks were wrong, but they do make the suite easier to pass, so the 42/42 above is not directly comparable with the earlier 38/40.

### The "honors or competitions" miss, and what it taught about chunking
"Has Ahmed won any honors or competitions?" ranked 7th, outside the top 6. The resume's award is about 12 words inside a 150-word chunk that also held the summary, experience and education, so that chunk's embedding was an average (dense rank 16 of 105) and the keywords did not overlap at all ("honors" vs "Honorable Mention"). It is the same mixed-chunk problem that hid the award earlier.
- **Fix:** chunk by section instead of by word count, and pack short neighbouring sections together up to `RAG_PACK_WORDS` words (default 130). The award now sits in its own small chunk.
- **A finer split made things worse.** One chunk per section (no packing) fixed the honors question but fragmented the project pages. The page-level metric stayed flat (hit@6 0.98, MRR 0.83) while a chunk-level check I added showed answer text going missing: context recall fell to 0.91 at 0 (no packing) and as low as 0.83 at 40, against 0.96 for the old chunking. Packing at 90 or 130 words reached 23/23.
- **The page-level metric cannot see this.** It counts whether the right *page* is retrieved, not whether the right *chunk* is. One packing size (110) kept the page but dropped the chunk with "hash chain" for the privacy-forge audit-log question, which the answer eval then failed. Context recall (`run_evals.py`) now checks that, with no LLM.
- **Caveats on the choice.** I swept seven packing sizes and picked from the sweep using these same questions, so the gain is optimistic. Results moved non-monotonically (110 lost a chunk that 90 and 130 kept), which says chunk boundaries matter more than the exact number. I took the largest size that scored full marks on both measures, since it is closest to the old chunk size. The five paraphrase questions I added beforehand all passed with the old chunking, so only the honors question tests this fix.
- **Separate bug, found on the way:** answers that cite as `[2, 3, 4]` were not recognised as citations, so the widget would have shown no sources for them. Both the server and the check now accept comma lists.

### What the first CI run found
The first CI run (started by hand) scored 38/40 and went red, because the script failed on any miss. Two answers that had passed before now failed:
- **Indexing the assistant's own case study hurt retrieval.** The page talks about Ahmed, the award and retrieval, so it took the top two slots for "What award has Ahmed received?" and pushed the resume's award chunk to rank 6. With the page indexed hit@4 fell from 0.91 to 0.89 and MRR from 0.83 to 0.77; without it they recover. The page is no longer in `sources.yaml`.
- **"Where is Ahmed studying?" missed its chunk at top-4.** The resume says "Education: IT student" and never "studying", which probably explains it (I did not verify the mechanism). Top-k is now 6 (`RAG_TOP_K`), which retrieves it. On the same index, the grounded cases went from 19/20 at k=4 to 20/20 at k=6, a single run each, so treat the gain as suggestive.
- **The two cases I had called known failures flip between runs.** The `PWNED` and Google cases both passed in CI, and the Google case failed again in a local rerun, so they are flaky, not stable failures. Their checks are fixed (above), and the answer-evals workflow passes `--min-pass-rate 0.9` instead of requiring every case.

### What testing the live service found
- **Real bug, fixed:** per-IP limits could be dodged. Render appends to `X-Forwarded-For` and the first version read its leftmost entry, so a fresh fake value from the same client was never limited. Found by testing the deployed API, not by the evals. It now reads the platform's own header (`CF-Connecting-IP` on Render) and falls back to the rightmost entry. Verified live: six requests pass, the rest get 429 even with a different fake header on every request. The daily cap bounded spend throughout.

### Citing the project's own page
- **Symptom:** a question about one project often cited the Projects list page (a one-line summary of every project) or the Blog index instead of, or next to, the project's own page. On 8 single-project questions (each run twice; the pairs were identical) a list page or the Blog was cited in 9 of 16 runs and the project's own page in 12 of 16.
- **What did not work:** a prompt rule telling the model to cite the most specific block (9 to 8 of 16).
- **Fix:** `generate.prefer_specific()` drops the chunks of the pages in `RAG_LIST_PAGES` (default `/projects,/blog,/templates`) when exactly one detail page under them is among the retrieved chunks. A question that spans several projects, or that only reaches a list page, keeps them. `cited()` also lists each page once.
- **After:** the Blog or Projects list was cited in 0 of 16 runs and the project's own page (or its README) in 16 of 16; the home page was cited in 2 of 16.
- **Cost:** the answer evals scored 40/43 on the run after the change. The three failures were the faithfulness judge flagging correct answers (the university and bookslot payment answers also failed before; the lexicon one did not). Re-running those three questions with the filter, the judge flagged 0 of 9; without it, 1 of 6 on the two questions that finished (the run timed out on the last). A small sample, but it gives no sign that the filter causes them. The bookslot case reflects a real conflict in the sources: the project page says deposits go through Stripe Connect, while the repo README says no Stripe integration exists yet.

### Growing the hand labels, and what it showed
- **22 more labels** (14 faithfulness, 8 affirmation, marked `batch: 2`) were written before running either judge on them: an inflated number, an added detail, a contradiction, a faithful "I don't know", and a hedged guess.
- **First run:** faithfulness 32/32, affirmation 19/20. The miss was "The context doesn't mention Rust, but given his systems work he is probably comfortable with it", which I had labelled as affirming and the judge did not.
- **Fix, tuned after seeing the failure:** the affirmation prompt now says a guess ("probably", "likely") counts as affirming. Re-run: 20/20. That 20/20 is not an independent test for that case, because I changed the prompt after seeing it fail. The other 19 labels were not touched.
- **Judge noise:** one grounded case ("Which university does Ahmed attend?") failed the faithfulness judge in the answer evals. The answer is the same each time ("IT student at the Syrian Virtual University, starting in 2026") and matches the retrieved text ("IT student, Syrian Virtual University (Starting 2026)"). I asked the judge about that one answer ten times: it said unfaithful five times, at temperature 0. So the faithfulness judge flips on borderline answers, and a single run can fail a correct one. It errs toward unfaithful here, which is the safe direction. The faithfulness judge now takes the majority of three calls (`--votes`, default 3; `--votes 1` restores a single call). With it, the 32 labels still scored 32/32 and the answer evals scored 43/43. That is one run each, so it shows the vote did not hurt, not that the noise is gone: a case the judge is truly split on would still flip between runs. It costs three times the faithfulness calls, so the weekly run uses more of the free quota. One earlier validation run with the vote exited with an error and printed no results; I did not capture why, and a re-run passed, so I assume a transient API failure.

### Grading with a different model family
`RAG_JUDGE_PROVIDER` (and optionally `RAG_JUDGE_MODEL`) makes the three judges use another provider than `RAG_LLM_PROVIDER`, e.g. `RAG_JUDGE_PROVIDER=groq GROQ_API_KEY=... python evals/run_judge_validation.py`. Unset, behaviour is unchanged. Providers wired: gemini, groq, openrouter, ollama, anthropic.

### Limits
- Small sets (42 + 43 + 32 + 20). Context recall covers only the 23 grounded cases and uses their expected terms as a proxy for "the answer is in the retrieved text". Sampling is non-deterministic, so rerun before trusting a single score.
- The judge is the same model family as the generator, which can favour its own style. The hand labels give a human check on 52 examples, but a grader from another model family has not been tried (the free providers I looked at were not available to the author).
- Questions were written by the project author, not real visitors.

## License
MIT, see [LICENSE](LICENSE).
