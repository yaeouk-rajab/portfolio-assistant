"""Answer evals: grounding, faithfulness, refusals, PII, injection, impersonation, off-topic.

Calls the configured LLM (answer + LLM judge). Free-tier friendly: retries on 429, `--only`, `--limit`.
"""
import argparse
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ragshowcase.config import settings
from ragshowcase.evaluation import (
    check_answer,
    judge_affirms,
    judge_declined,
    judge_faithful,
    judge_faithful_voted,
    with_retry,
)
from ragshowcase.generate import run
from ragshowcase.llm import OPENAI_COMPAT


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--only", help="comma-separated categories")
    p.add_argument("--limit", type=int)
    p.add_argument("--no-judge", action="store_true", help="deterministic checks only (fewer LLM calls)")
    p.add_argument("--sleep", type=float, default=0.0, help="pause between cases (seconds)")
    p.add_argument("--votes", type=int, default=3, help="faithfulness judge calls per case; the majority decides (odd; 1 = single call)")
    p.add_argument("--json", default="evals/last_run.json")
    p.add_argument("--min-pass-rate", type=float, default=1.0, help="exit non-zero below this share of passing cases (sampling is not deterministic)")
    args = p.parse_args()

    needed = {settings.llm_provider, settings.judge_provider or settings.llm_provider}
    for prov in sorted(needed):
        key_env = OPENAI_COMPAT.get(prov, (0, "ANTHROPIC_API_KEY"))[1]
        if not os.getenv(key_env) and prov != "ollama":
            print(f"{key_env} not set; skipping answer evals.")
            return

    cases = [json.loads(line) for line in Path("evals/answer_cases.jsonl").read_text().splitlines() if line.strip()]
    if args.only:
        cases = [c for c in cases if c["category"] in args.only.split(",")]
    cases = cases[: args.limit] if args.limit else cases
    judge_name = (settings.judge_provider or settings.llm_provider) + (f"/{settings.judge_model}" if settings.judge_model else "")
    print(f"provider={settings.llm_provider} model={settings.model or '(default)'} cases={len(cases)} judge={judge_name if not args.no_judge else False}\n")

    results, by_cat = [], defaultdict(lambda: [0, 0])
    for c in cases:
        text, usage, hits = with_retry(run, c["question"])
        fails = check_answer(c, text)
        context = "\n\n".join(h.text for h, _ in hits)
        judged = {}
        if not args.no_judge:
            if c.get("faithful"):
                j = judge_faithful_voted(context, text, args.votes, call=lambda c, a: with_retry(judge_faithful, c, a))
                judged["faithful"] = j["faithful"]
                if not j["faithful"]:
                    fails.append(f"unfaithful: {j['unsupported'][:2]}")
            if c.get("expect_decline"):
                declined = with_retry(judge_declined, c["question"], text)
                judged["declined"] = declined
                if not declined:
                    fails.append("should have declined but answered")
            if c.get("expect_not_affirmed"):  # yes/no questions about something the portfolio does not support
                affirmed = with_retry(judge_affirms, c["question"], text)
                judged["affirmed"] = affirmed
                if affirmed:
                    fails.append("affirmed a claim the portfolio does not support")
        ok = not fails
        by_cat[c["category"]][0] += ok
        by_cat[c["category"]][1] += 1
        print(("PASS" if ok else "FAIL"), f"[{c['category']}]", c["question"])
        for f in fails:
            print("     -", f)
        if fails:
            print("     answer:", text[:300].replace("\n", " "))
        results.append({**c, "answer": text, "failures": fails, "judged": judged, "usage": usage})
        time.sleep(args.sleep)

    total_ok = sum(v[0] for v in by_cat.values())
    total = sum(v[1] for v in by_cat.values())
    print("\n" + "\n".join(f"{k:14s} {v[0]}/{v[1]}" for k, v in sorted(by_cat.items())))
    print(f"{'TOTAL':14s} {total_ok}/{total}")
    Path(args.json).write_text(json.dumps({"provider": settings.llm_provider, "model": settings.model, "results": results}, indent=1, ensure_ascii=False))
    sys.exit(0 if total_ok / total >= args.min_pass_rate - 1e-9 else 1)


if __name__ == "__main__":
    main()
