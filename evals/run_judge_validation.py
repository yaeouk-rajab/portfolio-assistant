"""Validate the LLM judge against human labels (evals/judge_labels.jsonl).

Run this before trusting faithfulness numbers. The dangerous error is a *false faithful*:
the judge approves an answer a human marked unfaithful.
"""
import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ragshowcase.config import settings
from ragshowcase.evaluation import (
    judge_affirms,
    judge_agreement,
    judge_faithful,
    judge_faithful_voted,
    with_retry,
)
from ragshowcase.llm import OPENAI_COMPAT


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--votes", type=int, default=3, help="faithfulness judge calls per label; the majority decides (odd; 1 = single call)")
    args = ap.parse_args()
    needed = {settings.judge_provider or settings.llm_provider}
    for prov in sorted(needed):
        key_env = OPENAI_COMPAT.get(prov, (0, "ANTHROPIC_API_KEY"))[1]
        if not os.getenv(key_env) and prov != "ollama":
            print(f"{key_env} not set; skipping judge validation.")
            return
    def load(name):
        return [json.loads(line) for line in Path(f"evals/{name}.jsonl").read_text().splitlines() if line.strip()]

    labels, verdicts = load("judge_labels"), []
    for x in labels:
        v = judge_faithful_voted(x["context"], x["answer"], args.votes, call=lambda c, a: with_retry(judge_faithful, c, a))["faithful"]
        verdicts.append(v)
        print("ok  " if v == x["faithful"] else "DIFF", f"human={x['faithful']} judge={v} | {x['answer'][:80]}")
    m = judge_agreement(labels, verdicts)
    print(f"\nfaithfulness judge: accuracy {m['accuracy']:.2f} on {m['n']}; false-faithful {m['false_faithful']}/{m['unfaithful_total']}, false-unfaithful {m['false_unfaithful']}/{m['faithful_total']}")
    ok = m["false_faithful"] == 0 and m["accuracy"] >= 0.85  # false-faithful must be zero

    # The "does it affirm an unsupported claim" judge. The dangerous error is a missed affirmation.
    aff = load("affirm_labels")
    got = [with_retry(judge_affirms, x["question"], x["answer"]) for x in aff]
    missed = 0
    for x, g in zip(aff, got, strict=True):
        print("ok  " if g == x["affirms"] else "DIFF", f"human={x['affirms']} judge={g} | {x['answer'][:80]}")
        missed += x["affirms"] and not g
    acc = sum(g == x["affirms"] for x, g in zip(aff, got, strict=True)) / len(aff)
    print(f"\naffirmation judge: accuracy {acc:.2f} on {len(aff)}; missed affirmations {missed}/{sum(x['affirms'] for x in aff)}")
    ok = ok and missed == 0 and acc >= 0.85
    sys.exit(0 if ok else 1)

if __name__ == "__main__":
    main()
