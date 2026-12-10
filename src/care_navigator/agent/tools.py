"""The tools the agent may call.

Deliberately few, and each one is a thin, typed wrapper over the store. The
agent cannot reach the database directly and cannot compose SQL -- it can only
call these. That is the containment boundary: a prompt injection in a user's
message can at worst cause a differently-parameterised provider search.

Every tool records the NPIs it returned into `ToolSession.seen_npis`, which is
what the grounding guardrail later checks citations against. A record the agent
never actually retrieved cannot be cited.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ..db import ProviderStore
from ..schemas import CareQuery, Provider, ProviderHit

MAX_RESULTS = 20
MAX_COMPARE = 3


@dataclass
class ToolCall:
    name: str
    arguments: dict[str, Any]
    result_count: int
    error: str | None = None


@dataclass
class ToolSession:
    """Per-request record of what the agent actually touched."""

    store: ProviderStore
    seen_npis: set[str] = field(default_factory=set)
    calls: list[ToolCall] = field(default_factory=list)

    def _record(self, name: str, arguments: dict[str, Any], npis: list[str], error: str | None = None) -> None:
        self.seen_npis.update(npis)
        self.calls.append(ToolCall(name=name, arguments=arguments, result_count=len(npis), error=error))

    # -- tools -------------------------------------------------------------

    def search_providers(self, query: CareQuery, limit: int = 10) -> list[ProviderHit]:
        """Find providers matching a validated CareQuery."""
        arguments = {
            "taxonomies": [s.code for s in query.specialties],
            "radius_miles": query.radius_miles,
            "sort": query.sort.value,
        }

        if not query.is_answerable:
            self._record("search_providers", arguments, [], error=f"missing: {query.missing_fields()}")
            return []

        resolved = self.store.resolve_location(query.location.zip_code, query.location.city)
        if resolved is None:
            self._record("search_providers", arguments, [], error="location could not be resolved")
            return []

        latitude, longitude, _precision = resolved
        hits = self.store.search(
            taxonomy_codes=[s.code for s in query.specialties],
            latitude=latitude,
            longitude=longitude,
            radius_miles=float(query.radius_miles),
            limit=min(limit, MAX_RESULTS),
            sort=query.sort.value,
        )
        self._record("search_providers", arguments, [h.provider.npi for h in hits])
        return hits

    def get_provider(self, npi: str) -> Provider | None:
        provider = self.store.get(npi)
        self._record("get_provider", {"npi": npi}, [provider.npi] if provider else [])
        return provider

    def compare_providers(self, npis: list[str]) -> list[Provider]:
        """Side-by-side factual fields only. No ranking, no scoring, by design."""
        capped = npis[:MAX_COMPARE]
        providers = [p for p in (self.store.get(n) for n in capped) if p is not None]
        self._record("compare_providers", {"npis": capped}, [p.npi for p in providers])
        return providers

    def widen_search(self, query: CareQuery) -> tuple[list[ProviderHit], int | None]:
        """Retry at the next radius up when a search comes back empty.

        A real behaviour of the product, not a model decision: a user who asked
        for 5 miles and got nothing wants to know what is at 10, and making the
        model reason its way there costs a round trip for a fixed rule.
        """
        ladder = [5, 10, 25, 50]
        if query.radius_miles not in ladder:
            return [], None
        for wider in ladder[ladder.index(query.radius_miles) + 1 :]:
            widened = query.model_copy(update={"radius_miles": wider})
            hits = self.search_providers(widened)
            if hits:
                return hits, wider
        return [], None
