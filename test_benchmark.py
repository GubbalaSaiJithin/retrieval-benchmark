"""Offline tests. No external model, credentials or benchmark download needed."""
import json
from math import log2
from pathlib import Path
import tempfile
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from assets import get_file
from benchmark import retrieve, save_report
from evaluation import compare, evaluate, score
from retrieval import BM25, dense_rankings, fuse


class RetrievalTests(TestCase):
    def test_frequency_and_length_penalty(self):
        index = BM25({"A": "bike", "B": "bike bike", "C": "bike rack rail"})
        self.assertEqual(index.rank("BIKE! bike"), ["B", "A", "C"])

    def test_rare_terms_outweigh_common_terms(self):
        index = BM25({"A": "one bus", "B": "two bus", "C": "one ferry", "D": "bus bus"})
        self.assertEqual(index.rank("ferry bus")[0], "C")

    def test_empty_and_unknown_queries(self):
        self.assertEqual(BM25({"A": "map"}).rank("bike"), [])
        self.assertEqual(BM25({"A": "!!!"}).rank("map"), [])
        with self.assertRaises(ValueError):
            BM25({})

    def test_ties_use_lexical_ids(self):
        self.assertEqual(BM25({"2": "rail", "10": "rail"}).rank("rail", 1), ["10"])
        self.assertEqual(fuse(["a", "b"], ["b", "a"]), ["a", "b"])

    def test_consensus_document_rises_above_one_offs(self):
        self.assertEqual(fuse(["a", "b"], ["c", "b"]), ["b", "a", "c"])

    def test_no_double_counting(self):
        with self.assertRaises(ValueError):
            fuse(["a", "b", "a"])
        with self.assertRaises(ValueError):
            score(["a", "a"], {"a"})

    def test_dense_cosine(self):
        vectors = np.array([[1., 0.], [0., 1.], [-1., 0.], [0., 1.]])
        self.assertEqual(dense_rankings(["a", "b"], vectors), [["b", "a"], ["b", "a"]])

    def test_exclude_unmatched_documents_lexically(self):
        self.assertEqual(BM25({"1": "a", "2": "b"}).rank("b"), ["2"])


class MetricsTests(TestCase):
    def test_partial_recall_and_normalization(self):
        values = score(["a", "b", "c"], {"b", "d"})
        ideal = 1 + 1 / log2(3)
        self.assertAlmostEqual(values["ndcg@10"], (1 / log2(3)) / ideal)
        self.assertEqual(values["mrr@10"], 0.5)
        self.assertEqual(values["recall@10"], 0.5)
        self.assertEqual(values["first_hit"], 2)

    def test_cutoffs_and_misses(self):
        values = score([str(i) for i in range(1, 102)], {"11", "100", "101"})
        self.assertEqual(values["ndcg@10"], 0.0)
        self.assertEqual(values["mrr@10"], 0.0)
        self.assertAlmostEqual(values["recall@100"], 2 / 3)
        self.assertIsNone(score([], {"missing"})["first_hit"])

    def test_top_ten_ideal(self):
        docs = [str(i) for i in range(15)]
        self.assertEqual(score(docs, set(docs))["ndcg@10"], 1.0)

    def test_require_complete_comparison(self):
        with self.assertRaises(ValueError):
            evaluate({"bm25": {"a": []}}, {"a": {"d"}, "b": {"e"}})
        with self.assertRaises(ValueError):
            score(["a"], set())

    def test_macro_average(self):
        rankings = {"bm25": {"1": ["a"], "2": []}}
        summary, _ = evaluate(rankings, {"1": {"a"}, "2": {"b", "c"}})
        self.assertAlmostEqual(summary["scores"]["bm25"]["recall@10"], 0.5)

    def test_paired_bootstrap(self):
        comparison = compare(np.zeros(5))
        self.assertEqual(comparison["ci95"], [0., 0.])
        self.assertEqual(comparison["ties"], 5)
        values = np.array([-0.5, 0, 0.1, 0.3])
        self.assertEqual(compare(values), compare(values))
        self.assertEqual(compare(values)["wins"], 2)


class IntegrationTests(TestCase):
    def test_offline_checksum_failure_stops(self):
        with tempfile.TemporaryDirectory() as folder:
            f = Path(folder) / "data"
            f.write_bytes(b"corrupt")
            with self.assertRaises(ValueError):
                get_file("https://example.invalid/", f, "unexpected", True)
            self.assertEqual(f.read_bytes(), b"corrupt")

    def test_full_path_with_fixture_vectors(self):
        docs = {"1": "wind", "2": "rain"}
        queries = {"10": "rain", "20": "sun"}
        truth = {"10": {"2"}, "20": {"1"}}
        args = SimpleNamespace(lexical_only=False, offline=True, threads=1, rebuild=False)
        vectors = np.array([[1., 0.], [0., 1.], [0., 1.], [1., 0.]])
        with patch("benchmark.embedding_matrix", return_value=vectors):
            summary, rows = evaluate(retrieve(docs, queries, args), truth)
        self.assertEqual(summary["paired_ndcg@10"]["rrf-bm25"]["wins"], 1)
        summary["dataset"] = {"documents": 2, "queries": 2, "positive_pairs": 2}
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            save_report(out, summary, rows)
            self.assertEqual(json.loads((out / "summary.json").read_text()), summary)
            self.assertEqual(len((out / "queries.csv").read_text().splitlines()), 3)
            html = (out / "index.html").read_text(encoding="utf-8")
            self.assertIn("2 queries", html)
            self.assertNotIn("{{data}}", html)
