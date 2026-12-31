"""Three comparable rankers. None receives relevance labels."""
from __future__ import annotations

from collections import Counter, defaultdict
from math import log1p
import re

import numpy as np

K1 = 1.2
B = 0.75
DEPTH = 100
FUSION_K = 60


def terms(text: str) -> list[str]:
    return re.findall(r"\w+", text.casefold())


class BM25:
    """Precompute each token's per-document contribution in an inverted index."""

    def __init__(self, corpus: dict[str, str]):
        if not corpus:
            raise ValueError("Empty corpus")
        self.ids = sorted(corpus)
        postings = defaultdict(list)
        lengths = np.zeros(len(corpus))
        for index, doc_id in enumerate(self.ids):
            tokens = terms(corpus[doc_id])
            lengths[index] = len(tokens)
            for token, count in Counter(tokens).items():
                postings[token].append((index, count))

        self.index = {}
        if not postings:
            return
        penalty = K1 * (1 - B + B * lengths / lengths.mean())
        for token, occurrences in postings.items():
            df = len(occurrences)
            idf = log1p((len(corpus) - df + 0.5) / (df + 0.5))
            idx, tf = np.asarray(occurrences).T
            contribution = idf * tf * (K1 + 1) / (tf + penalty[idx])
            self.index[token] = idx, contribution

    def rank(self, query: str, depth: int = DEPTH) -> list[str]:
        scores = np.zeros(len(self.ids))
        for token in dict.fromkeys(terms(query)):
            if token in self.index:
                idx, values = self.index[token]
                scores[idx] += values
        # The IDs are already in lexical order, so stable sorting breaks ties by ID.
        top = np.argsort(-scores, kind="stable")[:depth]
        return [self.ids[i] for i in top if scores[i] > 0]


def dense_rankings(doc_ids: list[str], vectors: np.ndarray, depth: int = DEPTH):
    """Cosine similarity for normalized document vectors followed by query vectors."""
    split = len(doc_ids)
    if doc_ids != sorted(doc_ids) or not 0 < split < len(vectors):
        raise ValueError("Expected sorted document IDs followed by at least one query vector")
    scores = vectors[split:] @ vectors[:split].T
    order = np.argsort(-scores, axis=1, kind="stable")[:, :depth]
    return [[doc_ids[i] for i in top] for top in order]


def fuse(*rankings: list[str], depth: int = DEPTH) -> list[str]:
    """Reciprocal rank fusion with one vote per document per ranking."""
    scores = defaultdict(float)
    for ranking in rankings:
        if len(set(ranking)) != len(ranking):
            raise ValueError("Duplicate document in ranking")
        for i, doc_id in enumerate(ranking[:depth], start=1):
            scores[doc_id] += 1 / (FUSION_K + i)
    return sorted(scores, key=lambda doc_id: (-scores[doc_id], doc_id))[:depth]
