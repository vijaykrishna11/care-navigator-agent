"""Dense embeddings with an on-disk cache and an offline fallback.

Two things here are deliberate.

1. **The cache is content-addressed and permanent.** The NUCC corpus is static,
   so embedding it should cost money exactly once, ever. The cache key includes
   the model name, so switching models does not silently reuse stale vectors.

2. **There is an offline fallback.** A reviewer who clones this repo without an
   API key still gets a working hybrid retriever. The fallback is hashed
   character n-grams -- not a semantic model, and documented as such -- but it
   does give sub-word matching, which is enough to demonstrate the pipeline and
   to run the retrieval unit tests in CI without spending anything.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
from pathlib import Path
from collections.abc import Sequence
from typing import Protocol

DEFAULT_DIM = 256
_WORD = re.compile(r"[a-z0-9]+")


class Embedder(Protocol):
    name: str
    dim: int

    def embed(self, texts: Sequence[str]) -> list[list[float]]: ...


# --------------------------------------------------------------------------
# Offline fallback
# --------------------------------------------------------------------------


class HashingEmbedder:
    """Deterministic character-n-gram hashing into a fixed-dimension vector.

    This is a *lexical* method wearing a dense coat. It will match 'child' to
    'children' through shared trigrams, which plain BM25 cannot do without a
    stemmer, but it has no notion that 'depression' relates to 'psychiatry'.
    Use it for development, tests and CI -- never claim it as semantic search.
    """

    def __init__(self, dim: int = DEFAULT_DIM, ngram: int = 3) -> None:
        self.dim = dim
        self.ngram = ngram
        self.name = f"hashing-{ngram}gram-{dim}d"

    def _features(self, text: str) -> list[str]:
        words = _WORD.findall(text.lower())
        feats: list[str] = list(words)
        for word in words:
            padded = f"#{word}#"
            if len(padded) >= self.ngram:
                feats.extend(
                    padded[i : i + self.ngram]
                    for i in range(len(padded) - self.ngram + 1)
                )
        return feats

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for text in texts:
            vec = [0.0] * self.dim
            for feat in self._features(text):
                digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
                bucket = int.from_bytes(digest[:4], "big") % self.dim
                sign = 1.0 if digest[4] & 1 else -1.0  # signed hashing: limits collision bias
                vec[bucket] += sign
            out.append(l2_normalize(vec))
        return out


# --------------------------------------------------------------------------
# API-backed embedder
# --------------------------------------------------------------------------


class APIEmbedder:
    """Calls an OpenAI-compatible /v1/embeddings endpoint.

    Kept deliberately provider-agnostic: base_url and model come from config, so
    swapping to a local server or another vendor is an env change, not a code
    change. See DECISIONS.md on why there is no vendor SDK in this repo.
    """

    def __init__(
        self,
        model: str,
        api_key: str,
        base_url: str = "https://api.openai.com/v1",
        dim: int = 1536,
        batch_size: int = 128,
        timeout: float = 30.0,
    ) -> None:
        self.model = model
        self.name = model
        self.dim = dim
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.batch_size = batch_size
        self.timeout = timeout

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        import httpx  # imported lazily so the offline path needs no HTTP stack

        vectors: list[list[float]] = []
        with httpx.Client(timeout=self.timeout) as client:
            for start in range(0, len(texts), self.batch_size):
                batch = list(texts[start : start + self.batch_size])
                response = client.post(
                    f"{self.base_url}/embeddings",
                    headers={"Authorization": f"Bearer {self.api_key}"},
                    json={"model": self.model, "input": batch},
                )
                response.raise_for_status()
                payload = response.json()
                ordered = sorted(payload["data"], key=lambda d: d["index"])
                vectors.extend(l2_normalize(item["embedding"]) for item in ordered)
        return vectors


# --------------------------------------------------------------------------
# Caching wrapper
# --------------------------------------------------------------------------


class CachedEmbedder:
    """Wraps any Embedder with a content-addressed JSON cache on disk."""

    def __init__(self, inner: Embedder, cache_dir: str | Path = "data/embeddings") -> None:
        self.inner = inner
        self.name = inner.name
        self.dim = inner.dim
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._path = self.cache_dir / f"{_safe(self.name)}.json"
        self._cache: dict[str, list[float]] = {}
        if self._path.exists():
            try:
                self._cache = json.loads(self._path.read_text())
            except (json.JSONDecodeError, OSError):
                self._cache = {}  # a corrupt cache is a cache miss, not a crash
        self.hits = 0
        self.misses = 0

    @staticmethod
    def _key(text: str) -> str:
        return hashlib.sha256(text.encode("utf-8")).hexdigest()[:32]

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        keys = [self._key(t) for t in texts]
        missing = [(i, t) for i, (t, k) in enumerate(zip(texts, keys, strict=True)) if k not in self._cache]

        if missing:
            fresh = self.inner.embed([t for _, t in missing])
            for (i, _), vector in zip(missing, fresh, strict=True):
                self._cache[keys[i]] = vector
            self._flush()

        self.hits += len(texts) - len(missing)
        self.misses += len(missing)
        return [self._cache[k] for k in keys]

    def _flush(self) -> None:
        tmp = self._path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self._cache))
        tmp.replace(self._path)  # atomic: a killed process never leaves a partial cache


# --------------------------------------------------------------------------
# Vector helpers
# --------------------------------------------------------------------------


def l2_normalize(vector: Sequence[float]) -> list[float]:
    norm = math.sqrt(sum(v * v for v in vector))
    if norm == 0.0:
        return list(vector)
    return [v / norm for v in vector]


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    """Dot product. Both arguments are expected pre-normalised by l2_normalize."""
    return sum(x * y for x, y in zip(a, b, strict=True))


class DenseIndex:
    """Flat index with exhaustive search.

    Exhaustive is correct here: the NUCC corpus is under a thousand vectors, so
    an ANN structure would add a dependency and an approximation for no
    measurable latency win. This becomes the wrong choice somewhere around
    100k vectors -- noted in DECISIONS.md so the next person knows the boundary.
    """

    def __init__(self, embedder: Embedder) -> None:
        self.embedder = embedder
        self.doc_ids: list[str] = []
        self.vectors: list[list[float]] = []

    def build(self, documents: dict[str, str]) -> DenseIndex:
        self.doc_ids = list(documents.keys())
        self.vectors = self.embedder.embed([documents[d] for d in self.doc_ids])
        return self

    def search(self, query: str, top_k: int = 20) -> list[tuple[str, float]]:
        if not self.doc_ids:
            return []
        q = self.embedder.embed([query])[0]
        scored = [(doc_id, cosine(q, vec)) for doc_id, vec in zip(self.doc_ids, self.vectors, strict=True)]
        scored.sort(key=lambda pair: (-pair[1], pair[0]))
        return scored[:top_k]


def _safe(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]", "_", name)


def build_embedder(
    api_key: str | None = None,
    model: str | None = None,
    base_url: str | None = None,
    cache_dir: str | Path = "data/embeddings",
) -> Embedder:
    """Pick the best available embedder and wrap it in the cache."""
    api_key = api_key or os.getenv("EMBEDDING_API_KEY") or os.getenv("OPENAI_API_KEY")
    model = model or os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
    base_url = base_url or os.getenv("EMBEDDING_BASE_URL", "https://api.openai.com/v1")

    inner: Embedder = (
        APIEmbedder(model=model, api_key=api_key, base_url=base_url)
        if api_key
        else HashingEmbedder()
    )
    return CachedEmbedder(inner, cache_dir=cache_dir)
