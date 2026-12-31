"""Run a fixed BEIR SciFact retrieval experiment."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from assets import DATA_SHA, MODEL, REVISION, load_data
from dense import MAX_TOKENS, embedding_matrix
from evaluation import REPLICATES, SEED, evaluate
from retrieval import B, DEPTH, FUSION_K, K1, BM25, dense_rankings, fuse


def retrieve(docs, queries, args):
    print("Indexing lexical features ...", flush=True)
    index = BM25(docs)
    runs = {"bm25": {qid: index.rank(query) for qid, query in queries.items()}}
    if not args.lexical_only:
        vectors = embedding_matrix(list(docs.values()) + list(queries.values()),
                                   args.offline, args.threads, args.rebuild)
        dense = dense_rankings(list(docs), vectors)
        runs["minilm"] = dict(zip(queries, dense, strict=True))
        runs["rrf"] = {
            qid: fuse(runs["bm25"][qid], runs["minilm"][qid]) for qid in queries
        }
    return runs


def inspect(qid, docs, queries, truth, runs):
    print(f"\nQuery {qid}: {queries[qid]}")
    for docid in sorted(truth[qid]):
        print(f"\nJudged relevant {docid}: {docs[docid][:180]}…")
    for name, run in runs.items():
        hits = [i for i, d in enumerate(run[qid], 1) if d in truth[qid]]
        print(f"\n{name}  |  relevant ranks in top 100: {hits}")
        for i, docid in enumerate(run[qid][:3], 1):
            mark = "*" if docid in truth[qid] else " "
            print(f"{mark} {i}. [{docid}] {docs[docid][:145]}…")


def save_report(out: Path, summary: dict, rows: list):
    from report import render

    out.mkdir(exist_ok=True, parents=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    with (out / "queries.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    (out / "index.html").write_text(render(summary, rows), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true", help="Never download missing files")
    parser.add_argument("--rebuild", action="store_true", help="Ignore existing embedding cache")
    parser.add_argument("--threads", type=int, default=4, help="PyTorch CPU threads")
    parser.add_argument("--lexical-only", action="store_true", help="Skip MiniLM and fusion")
    parser.add_argument("--inspect", metavar="QUERY_ID", help="Inspect one query instead of exporting")
    parser.add_argument("--out", type=Path, help="Output folder (default: results or results-bm25)")
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    docs, queries, truth = load_data(args.offline)
    if args.inspect is not None and args.inspect not in queries:
        parser.error("Unknown test query. See the query_id column of results/queries.csv.")
    runs = retrieve(docs, queries, args)
    if args.inspect is not None:
        inspect(args.inspect, docs, queries, truth, runs)
        return
    summary, rows = evaluate(runs, truth)
    summary["dataset"] = {
        "name": "BEIR SciFact", "split": "test", "sha256": DATA_SHA,
        "documents": len(docs), "queries": len(queries),
        "positive_pairs": sum(map(len, truth.values())),
    }
    summary["parameters"] = {"bm25": {"k1": K1, "b": B}, "depth": DEPTH}
    if not args.lexical_only:
        summary["parameters"].update({
            "minilm": {"model": MODEL, "revision": REVISION, "max_tokens": MAX_TOKENS},
            "rrf_k": FUSION_K, "bootstrap": {"replicates": REPLICATES, "seed": SEED},
        })
    output = args.out or Path("results-bm25" if args.lexical_only else "results")
    save_report(output, summary, rows)
    print(json.dumps(summary, indent=2))
    print("Report written to", output / "index.html")


if __name__ == "__main__":
    main()
