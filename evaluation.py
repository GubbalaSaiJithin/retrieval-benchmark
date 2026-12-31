"""Query-level metrics and paired comparisons for binary judgments."""
from __future__ import annotations

from math import log2

import numpy as np

SEED = 42
REPLICATES = 10_000
METRICS = ("ndcg@10", "mrr@10", "recall@10", "recall@100")


def score(ranking: list[str], relevant: set[str]) -> dict:
    if not relevant or len(set(ranking)) != len(ranking):
        raise ValueError("Need a positive judgment and a ranking with unique IDs")
    hits = [i for i, d in enumerate(ranking[:100], start=1) if d in relevant]
    top = [i for i in hits if i <= 10]
    dcg = sum(1 / log2(i + 1) for i in top)
    ideal = sum(1 / log2(i + 1) for i in range(1, min(10, len(relevant)) + 1))
    return {
        "ndcg@10": dcg / ideal,
        "mrr@10": 1 / top[0] if top else 0.0,
        "recall@10": len(top) / len(relevant),
        "recall@100": len(hits) / len(relevant),
        "first_hit": hits[0] if hits else None,
    }


def compare(delta: np.ndarray) -> dict:
    """Resample whole paired query differences, retaining ties and losses."""
    rng = np.random.default_rng(SEED)
    sample_means = rng.choice(delta, (REPLICATES, len(delta)), replace=True).mean(axis=1)
    return {
        "mean_delta": float(delta.mean()),
        "ci95": np.quantile(sample_means, [0.025, 0.975]).tolist(),
        "wins": int(np.count_nonzero(delta > 0)),
        "ties": int(np.count_nonzero(delta == 0)),
        "losses": int(np.count_nonzero(delta < 0)),
    }


def evaluate(rankings: dict, truth: dict[str, set[str]]):
    if not rankings or not truth or any(set(run) != set(truth) for run in rankings.values()):
        raise ValueError("All methods must cover exactly the judged queries")
    rows = []
    for qid, relevant in truth.items():
        row = {"query_id": qid, "relevant_count": len(relevant)}
        for name, run in rankings.items():
            for metric, value in score(run[qid], relevant).items():
                row[f"{name}.{metric}"] = value
        rows.append(row)
    summary = {"scores": {}, "paired_ndcg@10": {}}
    for name in rankings:
        summary["scores"][name] = {
            metric: float(np.mean([row[f"{name}.{metric}"] for row in rows]))
            for metric in METRICS
        }
        if name != "bm25" and "bm25" in rankings:
            delta = np.array([r[f"{name}.ndcg@10"] - r["bm25.ndcg@10"] for r in rows])
            summary["paired_ndcg@10"][f"{name}-bm25"] = compare(delta)
    return summary, rows
