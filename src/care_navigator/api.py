"""HTTP surface.

Thin on purpose: parse, delegate to the pipeline, serialise. Any logic that
lives here instead of in `agent/` is logic the eval harness cannot reach, and
anything the evals cannot reach is untested by definition.
"""

from __future__ import annotations

import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

from .agent.loop import CareNavigator
from .agent.understand import QueryUnderstander
from .config import settings
from .db import ProviderStore
from .guardrails.clinical import ClinicalGuardrail
from .guardrails.grounding import GroundingGuardrail
from .ingest.sample_data import ZIP_CENTROIDS, is_synthetic
from .ingest.taxonomy import load_taxonomy
from .llm.client import LLMClient
from .obs.trace import Trace
from .retrieval.embeddings import build_embedder
from .retrieval.router import SpecialtyRouter

STATIC = Path(__file__).resolve().parent / "static"

state: dict[str, Any] = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Build indexes once at startup, not per request.

    The BM25 and dense indexes over the taxonomy take milliseconds to build and
    tens of milliseconds to query if rebuilt per call. Doing it here also means
    a bad taxonomy file fails the container's startup rather than its first
    user request.
    """
    entries = load_taxonomy(settings.taxonomy_csv)
    embedder = build_embedder(cache_dir=settings.embedding_cache)
    router = SpecialtyRouter(entries, embedder=embedder)
    store = ProviderStore(settings.db_path)
    llm = LLMClient()

    understander = QueryUnderstander(
        router,
        known_cities={city for _, city, _, _, _ in ZIP_CENTROIDS},
        llm=llm,
    )
    state["navigator"] = CareNavigator(
        store=store,
        understander=understander,
        clinical=ClinicalGuardrail(),
        grounding=GroundingGuardrail(strict=settings.strict_grounding),
        llm=llm,
    )
    state["store"] = store
    state["embedder"] = embedder
    state["llm"] = llm
    state["entries"] = entries
    state["synthetic"] = _corpus_is_synthetic(store)
    yield
    state.clear()


app = FastAPI(
    title="Care Navigator Agent",
    version="0.1.0",
    description="Plain-language healthcare provider search. Directory data only, never medical advice.",
    lifespan=lifespan,
)

_requests: dict[str, deque[float]] = defaultdict(deque)


@app.middleware("http")
async def rate_limit(request: Request, call_next):
    """Fixed-window limiter, per client address.

    In-process and therefore per-replica: good enough for a single container,
    and explicitly the wrong tool behind a load balancer. DECISIONS.md says
    what replaces it.
    """
    if request.url.path.startswith("/ask"):
        client = request.client.host if request.client else "unknown"
        now = time.time()
        window = _requests[client]
        while window and now - window[0] > 60:
            window.popleft()
        if len(window) >= settings.rate_limit_per_minute:
            return JSONResponse(status_code=429, content={"detail": "rate limit exceeded"})
        window.append(now)
    return await call_next(request)


class AskRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)
    include_trace: bool = False


class AskResponse(BaseModel):
    request_id: str
    answer: str
    refused: bool
    escalated: bool
    refusal_reason: str | None = None
    specialty: str | None = None
    specialty_code: str | None = None
    routing_confidence: float | None = None
    # What the system understood the place to be. Without this a client has to
    # infer the search area from the results themselves, which is wrong the
    # moment a result sits in a neighbouring city.
    location: str | None = None
    radius_miles: int | None = None
    results: list[dict[str, Any]] = []
    citations: list[dict[str, str]] = []
    widened_to_miles: int | None = None
    disclaimer: str
    synthetic_data: bool
    trace: dict[str, Any] | None = None


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    """The search page.

    Served from disk rather than templated: the page is static and talks to
    /ask over fetch, so there is no server-side rendering to keep in step with
    the API. /docs remains the developer surface.
    """
    return FileResponse(STATIC / "index.html", media_type="text/html")


@app.get("/health")
def health() -> dict[str, Any]:
    store: ProviderStore = state["store"]
    providers = store.count()
    # An unseeded database is the likeliest reason a fresh clone starts cleanly
    # and then answers nothing, so /health reports it rather than saying ok.
    return {
        "status": "ok" if providers else "degraded",
        "warning": None if providers else "provider database is empty - run scripts/seed_db.py",
        "providers": providers,
        "taxonomy_entries": len(state["entries"]),
        "embedder": state["embedder"].name,
        "llm": state["llm"].model if state["llm"].available else None,
        "synthetic_data": state["synthetic"],
    }


@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest) -> AskResponse:
    navigator: CareNavigator = state["navigator"]
    if len(request.query) > settings.max_query_chars:
        raise HTTPException(status_code=413, detail="query too long")

    trace = Trace()
    result = navigator.handle(request.query, trace=trace)
    answer = result.answer

    return AskResponse(
        request_id=trace.request_id,
        answer=answer.plain_text(),
        refused=answer.refused,
        escalated=answer.escalated,
        refusal_reason=answer.refusal_reason.value if answer.refusal_reason else None,
        specialty=answer.query.specialties[0].display if answer.query and answer.query.specialties else None,
        specialty_code=answer.query.specialties[0].code if answer.query and answer.query.specialties else None,
        routing_confidence=result.trace_record.get("routing_confidence"),
        location=answer.query.location.raw if answer.query and answer.query.location else None,
        radius_miles=answer.query.radius_miles if answer.query else None,
        results=[
            {
                "npi": hit.provider.npi,
                "name": hit.provider.name,
                "specialty": hit.provider.primary_taxonomy_display,
                "address": hit.nearest_location.address_line,
                "city": hit.nearest_location.city,
                "zip": hit.nearest_location.zip_code,
                "phone": hit.nearest_location.phone,
                "distance_miles": hit.distance_miles,
                "distance_is_approximate": hit.distance_is_approximate,
                "location_precision": hit.nearest_location.geocode_precision,
            }
            for hit in answer.hits
        ],
        citations=[
            {"record_id": c.record_id, "field": c.field, "source": c.source}
            for segment in answer.segments for c in segment.citations
        ],
        widened_to_miles=result.widened_to,
        disclaimer=answer.disclaimer,
        synthetic_data=state["synthetic"],
        trace=result.trace_record if request.include_trace else None,
    )


def _corpus_is_synthetic(store: ProviderStore) -> bool:
    """True if any loaded provider is fixture data, so the API can say so."""
    with store.connect() as conn:
        row = conn.execute("SELECT npi FROM providers LIMIT 50").fetchall()
    return any(is_synthetic(r["npi"]) for r in row)
