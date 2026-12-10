"""A small, provider-agnostic chat client.

No vendor SDK. The surface we need is one POST to a chat-completions endpoint,
and an SDK would bring a dependency, a release cadence, and an opinion about
retries we would have to work around anyway. DECISIONS.md expands on this.

What this adds over a bare HTTP call:
  * bounded retries with exponential backoff and jitter, on the error classes
    that are actually transient
  * a hard per-request timeout
  * token and cost accounting pushed into the active Trace
  * JSON-mode helper that returns parsed output or raises a typed error the
    repair loop can catch
"""

from __future__ import annotations

import json
import os
import random
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from ..obs.trace import Trace
from .pricing import cost_of

RETRYABLE_STATUS = frozenset({408, 409, 425, 429, 500, 502, 503, 504})


class LLMError(RuntimeError):
    pass


class LLMTimeout(LLMError):
    pass


class MalformedJSON(LLMError):
    """The model returned something that is not the JSON object we asked for.

    Carries the raw text so the repair loop can show the model its own output.
    """

    def __init__(self, message: str, raw: str) -> None:
        super().__init__(message)
        self.raw = raw


@dataclass
class Completion:
    text: str
    prompt_tokens: int
    completion_tokens: int
    cost_usd: float
    model: str
    attempts: int = 1

    def json(self) -> Any:
        try:
            return json.loads(self.text)
        except json.JSONDecodeError as exc:
            raise MalformedJSON(str(exc), self.text) from exc


class LLMClient:
    def __init__(
        self,
        model: str | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout: float = 30.0,
        max_retries: int = 3,
        temperature: float = 0.0,
    ) -> None:
        self.model = model or os.getenv("LLM_MODEL", "gpt-4o-mini")
        self.api_key = api_key or os.getenv("LLM_API_KEY") or os.getenv("OPENAI_API_KEY")
        self.base_url = (base_url or os.getenv("LLM_BASE_URL", "https://api.openai.com/v1")).rstrip("/")
        self.timeout = timeout
        self.max_retries = max_retries
        self.temperature = temperature

    @property
    def available(self) -> bool:
        """No key means no LLM. Every caller must have a non-LLM path, which is
        why the cascade exists and why the repo runs end to end without a key."""
        return bool(self.api_key)

    def complete(
        self,
        messages: Sequence[dict[str, str]],
        trace: Trace | None = None,
        json_object: bool = False,
        max_tokens: int = 800,
    ) -> Completion:
        if not self.available:
            raise LLMError("no API key configured; callers must fall back")

        import httpx  # lazy: the offline path never imports an HTTP stack

        payload: dict[str, Any] = {
            "model": self.model,
            "messages": list(messages),
            "temperature": self.temperature,
            "max_tokens": max_tokens,
        }
        if json_object:
            payload["response_format"] = {"type": "json_object"}

        last_error: Exception | None = None

        for attempt in range(1, self.max_retries + 1):
            try:
                with httpx.Client(timeout=self.timeout) as client:
                    response = client.post(
                        f"{self.base_url}/chat/completions",
                        headers={"Authorization": f"Bearer {self.api_key}"},
                        json=payload,
                    )

                if response.status_code in RETRYABLE_STATUS:
                    last_error = LLMError(f"HTTP {response.status_code}: {response.text[:200]}")
                    self._sleep(attempt, response.headers.get("retry-after"))
                    continue

                response.raise_for_status()
                body = response.json()

                usage = body.get("usage") or {}
                prompt_tokens = int(usage.get("prompt_tokens", 0))
                completion_tokens = int(usage.get("completion_tokens", 0))
                cost = cost_of(self.model, prompt_tokens, completion_tokens)

                if trace is not None:
                    trace.record_usage(prompt_tokens, completion_tokens, cost)

                return Completion(
                    text=body["choices"][0]["message"]["content"] or "",
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    cost_usd=cost,
                    model=self.model,
                    attempts=attempt,
                )

            except httpx.TimeoutException as exc:
                last_error = LLMTimeout(str(exc))
                self._sleep(attempt)
            except httpx.HTTPError as exc:
                last_error = LLMError(str(exc))
                self._sleep(attempt)

        raise LLMError(f"failed after {self.max_retries} attempts: {last_error}")

    def _sleep(self, attempt: int, retry_after: str | None = None) -> None:
        if retry_after:
            try:
                time.sleep(min(float(retry_after), 20.0))
                return
            except ValueError:
                pass
        # Full jitter: avoids a thundering herd when several workers retry together.
        time.sleep(random.uniform(0, min(2 ** attempt * 0.5, 8.0)))
