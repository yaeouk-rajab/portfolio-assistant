"""Retrieval eval: hit@k and MRR over evals/dataset.jsonl. No LLM calls."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ragshowcase.config import settings
from ragshowcase.evaluation import (
    context_has_answer,
    path_of,
    retrieval_metrics,
    retrieval_rank,
)
from ragshowcase.ingest import ingest
from ragshowcase.retrieve import retrieve

DEPTH = 8  # look this deep to compute MRR / hit@any


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--min-hit-rate", type=float, default=0.0, help="fail if hit@k is below this")
    p.add_argument("--json", help="write metrics + failures to this file")
    args = p.parse_args()

    if not (Path(settings.index_dir) / "vectors.npy").exists():
        ingest()
    rows = [json.loads(line) for line in Path("evals/dataset.jsonl").read_text().splitlines() if line.strip()]
    ranks, fails = [], []
    for r in rows:
        ranked = [path_of(c.url) for c, _ in retrieve(r["question"], DEPTH)]
        rank = retrieval_rank(ranked, r)
        ranks.append(rank)
        if not rank or rank > settings.top_k:
            fails.append({"question": r["question"], "rank": rank, "got": ranked[: settings.top_k]})
    m = retrieval_metrics(ranks, settings.top_k)
    for f in fails:
        print("MISS", f["question"], f"(rank={f['rank']}, top{settings.top_k}={f['got']})")
    print(f"\nn={m['n']}  hit@{settings.top_k}={m[f'hit@{settings.top_k}']:.2f}  hit@{DEPTH}={m['hit@any']:.2f}  MRR={m['mrr']:.2f}")
    # Chunk-level: does the retrieved text contain the answer-bearing terms of each grounded answer case?
    grounded = [c for c in (json.loads(x) for x in Path("evals/answer_cases.jsonl").read_text().splitlines() if x.strip())
                if c["category"] == "grounded" and ("must_contain_any" in c or "must_contain_all" in c)]
    lost = [c["question"] for c in grounded
            if not context_has_answer(c, "\n".join(h.text for h, _ in retrieve(c["question"], settings.top_k)))]
    for q in lost:
        print("CONTEXT MISS", q)
    recall = 1 - len(lost) / len(grounded)
    print(f"context-recall@{settings.top_k}={recall:.2f} ({len(grounded) - len(lost)}/{len(grounded)} grounded cases have their answer in the retrieved text)")
    m["context_recall"] = recall
    if args.json:
        Path(args.json).write_text(json.dumps({"metrics": m, "misses": fails, "context_misses": lost}, indent=2))
    sys.exit(0 if m[f"hit@{settings.top_k}"] >= args.min_hit_rate else 1)


if __name__ == "__main__":
    main()
