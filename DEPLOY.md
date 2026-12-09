# Deploying the API

The assistant is one small container (FastAPI + a baked-in search index and embedding model).
Your portfolio is static, so the API needs its own host. Two ready-made configs: **Fly.io** (`fly.toml`)
and **Render** (`render.yaml`). Check each host's current pricing and free-tier terms yourself; they change.

You need: a host account, a Gemini API key (https://aistudio.google.com), and this repo.

## Why exactly one instance
Rate limits and the daily cap are counted **in memory**. Two instances would each allow the full limit, and a
restart resets the counters. So run one always-on instance. If the host sleeps idle services (Render's free plan
does), the counters reset on every wake-up: the Gemini free-tier quota is then your only hard spending backstop.

## Option A: Fly.io
```bash
# 1. install flyctl, then:
fly auth login
# 2. pick a unique app name and put it in fly.toml (app = "..."), then:
fly launch --no-deploy --copy-config
# 3. the key is a secret, never a file:
fly secrets set GEMINI_API_KEY=your-key-here
# 4. build (this fetches your site + READMEs and bakes the index) and deploy:
fly deploy
```

## Option B: Render
New > Blueprint > pick this repo (it reads `render.yaml`). Paste `GEMINI_API_KEY` when asked.
Free plan facts (from Render's docs; check them yourself): 512 MB RAM and a small CPU share, the service spins down
after about 15 minutes without traffic and takes about a minute to wake on the next request, and 750 free
instance-hours a month per workspace. This app peaks around 280 MB, so it fits. The first question after an idle
spell can be slow or fail once; asking again works.

## Check it works
```bash
URL=https://YOUR-APP.fly.dev        # or your Render URL
curl $URL/health                    # {"status":"ok"}
curl -N -X POST $URL/ask/stream -H 'content-type: application/json' \
     -d '{"question":"What has Ahmed shipped to production?"}'
```
You should see `event: sources`, many `event: token`, then `event: done`. From a browser on another site the
request must be blocked by CORS (only `RAG_ALLOWED_ORIGINS` may call it).

## Connect your portfolio
1. In the portfolio repo set a repository variable `PUBLIC_ASSISTANT_URL` to the API URL (no trailing slash).
2. Add it to the build step of `.github/workflows/deploy.yml`:
   ```yaml
   - run: npm run build
     env:
       PUBLIC_ASSISTANT_URL: ${{ vars.PUBLIC_ASSISTANT_URL }}
   ```
3. Deploy the site as usual. With the variable unset the widget stays off.

## Operating it
| Task | How |
|---|---|
| Refresh what the assistant knows | Redeploy: the image rebuild re-fetches the site and READMEs. `deploy-fly.yml` does this on demand or weekly once you add the `FLY_API_TOKEN` secret and `FLY_APP` variable. |
| Logs | `fly logs`. Each request logs duration and token counts, **never the question text**. |
| Rotate the API key | `fly secrets set GEMINI_API_KEY=new-key`, then revoke the old one in AI Studio. |
| Change limits | env vars in `.env.example` (`RAG_RATE_PER_MIN`, `RAG_DAILY_CAP`, ...), then redeploy. |
| Add a private PDF | Remove the `data/docs/*` line from `.dockerignore`, put the file in `data/docs/`, deploy from your machine. Don't commit it. |

## Client IP and rate limits (important)
The per-visitor limits are keyed on the client's IP. Behind a proxy that must come from a header the **platform**
sets, never from one the visitor can fill in. `X-Forwarded-For` is not safe on its own: Render only *appends* to it, so a
visitor can send fake values and dodge the limit (this was found and fixed in testing). Set `RAG_TRUST_PROXY=1` **and**
`RAG_CLIENT_IP_HEADER` (`CF-Connecting-IP` on Render, `Fly-Client-IP` on Fly; both are in the config files). Test it:
send 8 requests with one fake `X-Forwarded-For`, then one more with a different fake value. Both must be rate-limited (429).

## Keeping the index fresh
The index is built into the image, and Docker reuses that cached layer unless something it depends on changes, so a
changed page or README does not reach the service on its own. `.github/workflows/index-stamp.yml` fixes that: daily
(and on demand from the Actions tab) it fetches every source in `sources.yaml`, hashes the cleaned text, and commits
`index-stamp.txt` only when the hash changed. The Dockerfile copies that file in before `rag ingest`, so the new hash
busts the cache and the host's auto-deploy rebuilds with fresh content. No secrets are needed.

- If any listed source cannot be fetched, the job fails **without** committing, so a site outage never triggers a rebuild
  with a thinner index. A failed run needs a look: usually a page was renamed or removed in `sources.yaml`.
- After you publish a page you want indexed, run the workflow by hand instead of waiting for the next daily run.
- The commit goes to `main`; if you protect that branch, allow the Actions bot to push or the job will fail.
- GitHub pauses scheduled workflows after 60 days without repository activity. Re-enable it from the Actions tab.
- `python -m ragshowcase.stamp --check` shows whether the stamp is stale without writing it.

## Known limits
- Counters reset on restart (see above). Redis would fix that if you ever need more than one instance.
- Questions go to the AI provider (Gemini). On a free tier the provider may use prompts to improve its products.
  The widget tells visitors not to enter personal data.
- `fly.toml` and `render.yaml` are syntax-checked but were not run through the hosts' own validators, and the
  Docker image itself was not built in the authoring environment (no Docker daemon). The same steps were replayed in a
  clean directory and passed; expect to fix small host-specific things on the first deploy.
