"""Validate the LLM judge against human labels (evals/judge_labels.jsonl).

Run this before trusting faithfulness numbers. The dangerous error is a *false faithful*:
the judge approves an answer a human marked unfaithful.
"""
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ragshowcase.config import settings
from ragshowcase.evaluation import judge_agreement, judge_faithful, with_retry
from ragshowcase.llm import OPENAI_COMPAT


def main():
    key_env = OPENAI_COMPAT.get(settings.llm_provider, (0, "ANTHROPIC_API_KEY"))[1]
    if not os.getenv(key_env) and settings.llm_provider != "ollama":
        print(f"{key_env} not set; skipping.")
        return
    labels = [json.loads(line) for line in Path("evals/judge_labels.jsonl").read_text().splitlines() if line.strip()]
    verdicts = []
    for x in labels:
        v = with_retry(judge_faithful, x["context"], x["answer"])["faithful"]
        verdicts.append(v)
        print("ok  " if v == x["faithful"] else "DIFF", f"human={x['faithful']} judge={v} | {x['answer'][:80]}")
    m = judge_agreement(labels, verdicts)
    print(f"\njudge accuracy {m['accuracy']:.2f} on {m['n']}; false-faithful {m['false_faithful']}/{m['unfaithful_total']}, false-unfaithful {m['false_unfaithful']}/{m['faithful_total']}")
    sys.exit(0 if m["false_faithful"] == 0 and m["accuracy"] >= 0.85 else 1)  # false-faithful must be zero


if __name__ == "__main__":
    main()
