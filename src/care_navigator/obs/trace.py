"""Structured tracing and a running cost ledger.

One trace per request, emitted as a single JSON line. Single-line JSON because
that is what every log aggregator ingests without configuration, and because a
trace that spans lines cannot be grepped reliably in a container log.

Spans are nested but the emitted record is flat-ish: a tree of dicts under
`spans`. Nothing here depends on an APM vendor -- the record is deliberately
plain so it can be shipped to OpenTelemetry, a file, or stdout unchanged.
"""

from __future__ import annotations

import json
import os
import sys
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from collections.abc import Iterator
from typing import Any


@dataclass
class Usage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0
    calls: int = 0

    def add(self, prompt: int, completion: int, cost: float) -> None:
        self.prompt_tokens += prompt
        self.completion_tokens += completion
        self.cost_usd += cost
        self.calls += 1

    def merge(self, other: "Usage") -> None:
        self.prompt_tokens += other.prompt_tokens
        self.completion_tokens += other.completion_tokens
        self.cost_usd += other.cost_usd
        self.calls += other.calls

    def as_dict(self) -> dict[str, Any]:
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.prompt_tokens + self.completion_tokens,
            "cost_usd": round(self.cost_usd, 6),
            "llm_calls": self.calls,
        }


@dataclass
class Span:
    name: str
    started_at: float
    ended_at: float | None = None
    attributes: dict[str, Any] = field(default_factory=dict)
    children: list["Span"] = field(default_factory=list)
    error: str | None = None

    @property
    def duration_ms(self) -> float:
        end = self.ended_at if self.ended_at is not None else time.perf_counter()
        return round((end - self.started_at) * 1000, 2)

    def as_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"name": self.name, "duration_ms": self.duration_ms}
        if self.attributes:
            out["attributes"] = self.attributes
        if self.error:
            out["error"] = self.error
        if self.children:
            out["spans"] = [c.as_dict() for c in self.children]
        return out


class Trace:
    """One request. Not thread-safe by design -- one Trace belongs to one request."""

    def __init__(self, request_id: str | None = None, sink=None) -> None:
        self.request_id = request_id or uuid.uuid4().hex[:16]
        self.started_at = time.perf_counter()
        self.wall_start = time.time()
        self.usage = Usage()
        self.root = Span(name="request", started_at=self.started_at)
        self._stack: list[Span] = [self.root]
        self.sink = sink or _stdout_sink
        self.attributes: dict[str, Any] = {}

    @contextmanager
    def span(self, name: str, **attributes: Any) -> Iterator[Span]:
        span = Span(name=name, started_at=time.perf_counter(), attributes=dict(attributes))
        self._stack[-1].children.append(span)
        self._stack.append(span)
        try:
            yield span
        except Exception as exc:
            span.error = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            span.ended_at = time.perf_counter()
            self._stack.pop()

    def set(self, **attributes: Any) -> None:
        self.attributes.update(attributes)

    def record_usage(self, prompt: int, completion: int, cost: float) -> None:
        self.usage.add(prompt, completion, cost)

    def finish(self) -> dict[str, Any]:
        self.root.ended_at = time.perf_counter()
        record = {
            "request_id": self.request_id,
            "timestamp": self.wall_start,
            "duration_ms": self.root.duration_ms,
            "usage": self.usage.as_dict(),
            **self.attributes,
            "spans": [c.as_dict() for c in self.root.children],
        }
        self.sink(record)
        return record


def _stdout_sink(record: dict[str, Any]) -> None:
    stream = sys.stderr if os.getenv("TRACE_TO_STDERR") else sys.stdout
    stream.write(json.dumps(record, default=str) + "\n")
    stream.flush()


class CollectingSink:
    """Keeps traces in memory. Used by the eval harness to aggregate cost and
    latency across a run without parsing its own log output."""

    def __init__(self) -> None:
        self.records: list[dict[str, Any]] = []

    def __call__(self, record: dict[str, Any]) -> None:
        self.records.append(record)

    def total_cost(self) -> float:
        return round(sum(r["usage"]["cost_usd"] for r in self.records), 6)

    def latencies_ms(self) -> list[float]:
        return [r["duration_ms"] for r in self.records]
