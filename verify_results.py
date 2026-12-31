"""Audit the archived run without downloading the model or the corpus."""
import csv
import json
from pathlib import Path

import numpy as np

from assets import DATA_SHA, REVISION
from evaluation import METRICS, compare
from report import render


def verify(folder: Path) -> None:
    summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    with (folder / "queries.csv").open(encoding="utf-8", newline="") as stream:
        raw = list(csv.DictReader(stream))

    if summary["dataset"]["sha256"] != DATA_SHA or summary["parameters"]["minilm"]["revision"] != REVISION:
        raise ValueError("This run used different data or model assets")
    rows = []
    for line in raw:
        row = {}
        for key, value in line.items():
            if key == "query_id":
                row[key] = value
            elif key == "relevant_count" or key.endswith(".first_hit"):
                row[key] = int(value) if value else None
            else:
                row[key] = float(value)
        rows.append(row)
    dataset = summary["dataset"]
    if len(rows) != dataset["queries"] or len(set(r["query_id"] for r in rows)) != len(rows):
        raise ValueError("Inconsistent query count")
    if sum(r["relevant_count"] for r in rows) != dataset["positive_pairs"]:
        raise ValueError("Inconsistent relevance counts")
    for method in ("bm25", "minilm", "rrf"):
        for metric in METRICS:
            values = np.array([r[f"{method}.{metric}"] for r in rows])
            if not np.all((0 <= values) & (values <= 1)):
                raise ValueError(f"{method} {metric} outside [0,1]")
            np.testing.assert_allclose(values.mean(), summary["scores"][method][metric])
        for r in rows:
            rank = r[f"{method}.first_hit"]
            mrr = 1 / rank if rank and rank <= 10 else 0
            if (r[f"{method}.mrr@10"] != mrr or
                    r[f"{method}.recall@10"] > r[f"{method}.recall@100"]):
                raise ValueError(f"Bad metrics for query {r['query_id']}")
        if method != "bm25":
            deltas = np.array([r[f"{method}.ndcg@10"] - r["bm25.ndcg@10"] for r in rows])
            against_baseline = summary["paired_ndcg@10"][f"{method}-bm25"]
            for key, value in compare(deltas).items():
                np.testing.assert_allclose(value, against_baseline[key])
    if render(summary, rows) != (folder / "index.html").read_text(encoding="utf-8"):
        raise ValueError("Interactive report is stale. Regenerate it with benchmark.py.")
    print(f"Verified {len(rows)} query rows, all metric averages, paired comparisons and HTML.")


if __name__ == "__main__":
    verify(Path("results"))
