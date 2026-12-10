"""Okapi BM25, implemented directly.

Written out rather than pulled from `rank_bm25` for three reasons: it removes a
dependency from the hot path, it lets us control tokenisation for a clinical
vocabulary (hyphens and slashes carry meaning in NUCC labels), and it makes the
scoring inspectable when a routing eval regresses.

Reference: Robertson & Zaragoza, "The Probabilistic Relevance Framework:
BM25 and Beyond" (2009). k1 and b use the usual defaults.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field

_TOKEN = re.compile(r"[a-z0-9]+")

# Terms that appear in nearly every NUCC label and carry no discriminating
# signal. BM25's IDF already damps these; removing them also shortens documents,
# which makes the length normalisation behave more sensibly on short labels.
_STOPWORDS = frozenset(
    {
        "a", "an", "and", "the", "of", "or", "for", "to", "in", "on", "with",
        "my", "me", "i", "is", "are", "was", "were", "be", "been", "have", "has",
        "need", "needs", "want", "wants", "looking", "find", "near", "nearby",
    }
)


def tokenize(text: str) -> list[str]:
    """Lowercase, split on non-alphanumerics, drop stopwords and bare digits.

    Bare digits are dropped because ages ("7 year old") would otherwise match
    taxonomy codes, which are alphanumeric.
    """
    return [
        t
        for t in _TOKEN.findall(text.lower())
        if t not in _STOPWORDS and not t.isdigit()
    ]


@dataclass
class BM25Index:
    """An in-memory BM25 index over a small, static corpus.

    The NUCC taxonomy is ~870 entries, so an in-memory index rebuilt at startup
    is the right call -- it removes a service dependency and indexing takes
    milliseconds. This would be the wrong call for the provider corpus, which
    is why providers are queried from SQLite instead.
    """

    k1: float = 1.5
    b: float = 0.75

    doc_ids: list[str] = field(default_factory=list)
    doc_tokens: list[list[str]] = field(default_factory=list)
    doc_freqs: list[Counter] = field(default_factory=list)
    doc_lengths: list[int] = field(default_factory=list)
    df: Counter = field(default_factory=Counter)
    avg_doc_length: float = 0.0

    def add(self, doc_id: str, text: str) -> None:
        tokens = tokenize(text)
        self.doc_ids.append(doc_id)
        self.doc_tokens.append(tokens)
        freqs = Counter(tokens)
        self.doc_freqs.append(freqs)
        self.doc_lengths.append(len(tokens))
        for term in freqs:
            self.df[term] += 1

    def finalize(self) -> "BM25Index":
        n = len(self.doc_lengths)
        self.avg_doc_length = (sum(self.doc_lengths) / n) if n else 0.0
        return self

    def _idf(self, term: str) -> float:
        """Robertson/Sparck-Jones IDF with the +0.5 smoothing, floored at zero.

        The floor matters: without it, a term appearing in more than half the
        corpus gets a negative weight and actively pushes documents down, which
        produces bizarre results on a corpus this small.
        """
        n = len(self.doc_ids)
        df = self.df.get(term, 0)
        if df == 0:
            return 0.0
        return max(0.0, math.log((n - df + 0.5) / (df + 0.5) + 1.0))

    def search(self, query: str, top_k: int = 20) -> list[tuple[str, float]]:
        terms = tokenize(query)
        if not terms or not self.doc_ids:
            return []

        idf_cache = {t: self._idf(t) for t in set(terms)}
        scored: list[tuple[str, float]] = []

        for i, doc_id in enumerate(self.doc_ids):
            freqs = self.doc_freqs[i]
            length = self.doc_lengths[i]
            norm = self.k1 * (1 - self.b + self.b * (length / self.avg_doc_length)) if self.avg_doc_length else self.k1

            score = 0.0
            for term in terms:
                tf = freqs.get(term, 0)
                if tf:
                    score += idf_cache[term] * (tf * (self.k1 + 1)) / (tf + norm)

            if score > 0:
                scored.append((doc_id, score))

        scored.sort(key=lambda pair: (-pair[1], pair[0]))
        return scored[:top_k]

    def explain(self, query: str, doc_id: str) -> dict[str, float]:
        """Per-term contribution for one document. Used when an eval regresses."""
        if doc_id not in self.doc_ids:
            return {}
        i = self.doc_ids.index(doc_id)
        freqs, length = self.doc_freqs[i], self.doc_lengths[i]
        norm = self.k1 * (1 - self.b + self.b * (length / self.avg_doc_length)) if self.avg_doc_length else self.k1
        out: dict[str, float] = {}
        for term in tokenize(query):
            tf = freqs.get(term, 0)
            if tf:
                out[term] = self._idf(term) * (tf * (self.k1 + 1)) / (tf + norm)
        return out


def build_index(documents: dict[str, str], k1: float = 1.5, b: float = 0.75) -> BM25Index:
    index = BM25Index(k1=k1, b=b)
    for doc_id, text in documents.items():
        index.add(doc_id, text)
    return index.finalize()
