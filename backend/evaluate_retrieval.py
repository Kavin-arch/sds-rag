"""Run a small, repeatable retrieval benchmark against the configured index.

Dataset JSON format:
[{"question":"...", "documents":["file.pdf"], "expected_sections":[2,8]}]
"""

import argparse
import json
from pathlib import Path
from typing import Any

from main import retrieve


def evaluate_cases(cases: list[dict[str, Any]], mode: str = "hybrid", k: int = 8) -> dict[str, Any]:
    if not cases:
        raise ValueError("The evaluation dataset must contain at least one case.")
    hits = 0
    reciprocal_ranks = []
    evaluated = []
    for case in cases:
        expected = {int(value) for value in case.get("expected_sections", [])}
        documents = case.get("documents")
        results = retrieve(case["question"], documents, mode, False)[:k]
        ranks = [rank for rank, row in enumerate(results, start=1)
                 if int(row["metadata"]["section"]) in expected
                 and (documents is None or row["metadata"]["document"] in documents)]
        hit = bool(ranks)
        hits += int(hit)
        reciprocal_ranks.append(1 / ranks[0] if ranks else 0.0)
        evaluated.append({
            "question": case["question"],
            "hit": hit,
            "reciprocal_rank": reciprocal_ranks[-1],
            "expected_sections": sorted(expected),
            "retrieved": [
                {"document": row["metadata"]["document"], "section": row["metadata"]["section"], "rank": rank}
                for rank, row in enumerate(results, start=1)
            ],
        })
    total = len(cases)
    return {"mode": mode, "k": k, "count": total, "hit_rate": hits / total,
            "mrr": sum(reciprocal_ranks) / total, "cases": evaluated}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--mode", choices=("hybrid", "dense", "sparse"), default="hybrid")
    parser.add_argument("--k", type=int, default=8)
    args = parser.parse_args()
    if args.k < 1:
        parser.error("--k must be at least 1")
    cases = json.loads(args.dataset.read_text(encoding="utf-8"))
    print(json.dumps(evaluate_cases(cases, args.mode, args.k), indent=2))


if __name__ == "__main__":
    main()
