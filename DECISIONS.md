# Decisions

Why things are the way they are, and what was rejected. Where a decision has a
boundary — a point at which it stops being right — the boundary is written down,
because the next person to touch this needs it more than they need the rationale.

---

## 1. A cascade, not a model call

**Decision.** Specialty routing runs TF-IDF and hybrid retrieval first and calls an
LLM only when the fused margin is thin.

**Why.** Measured, not assumed. The TF-IDF baseline gets **0.933** top-1 and the
hybrid retriever **0.917**, both in well under a millisecond and at zero marginal
cost. An LLM call is ~500 ms and a real per-query cost. Spending that on the 92% of
queries the cheap paths already answer correctly would be paying for nothing.

The signal that makes this work is the confidence margin: **all five routing
failures are flagged low-confidence and escalated.** The cheap path is not just
usually right, it knows when it is unsure. Without that property a cascade is just
a worse router.

**Rejected.** LLM-first routing. It would score higher in isolation and cost ~60×
more per query for a handful of queries, with no ability to run the eval suite in
CI for free.

**Boundary.** If the escalation rate climbs much above its current 0.58 as the
taxonomy grows, the margin threshold is doing too little work and should be
recalibrated against a held-out split rather than nudged by hand.

---

## 2. BM25 and RRF written out, not imported

**Decision.** `rank_bm25` and any fusion library are not dependencies.

**Why.** Three reasons, in order of weight. (1) When a routing eval regresses, I need
per-term score attribution to find out why — `BM25Index.explain()` exists for that
and no library exposes it. (2) Tokenisation for a clinical vocabulary is not generic:
hyphens and slashes carry meaning in NUCC labels, and bare digits must be dropped or
"7 year old" matches the digits inside taxonomy codes. (3) It is ~90 lines in the hot
path.

**Rejected.** Treating retrieval as a black box. The one time it mattered — adult
queries routing to Pediatric Dentistry — the cause was term frequency inside the
alias list, which is invisible without score attribution.

---

## 3. Reciprocal rank fusion over score blending

**Decision.** Fuse BM25 and dense rankings with RRF at k=60.

**Why.** BM25 scores are unbounded and corpus-dependent; cosine similarities sit in
[-1, 1]. Any weighted blend of the two needs a normalisation that has to be retuned
whenever the corpus changes. RRF uses only ranks, so it needs no tuning, and a
retriever that returns nothing contributes nothing rather than dragging a document
down. k=60 is the value from Cormack et al. (2009); a sweep on the dev split moved
top-1 by less than one query, so it stayed.

**Rejected.** Score normalisation with a tuned α. More knobs, no measured gain.

---

## 4. Exhaustive vector search

**Decision.** `DenseIndex` scans every vector. No ANN index.

**Why.** The taxonomy is ~870 vectors at most. An exhaustive scan is sub-millisecond
and exact; an ANN structure adds a dependency, an index-build step, and an
approximation, in exchange for nothing measurable.

**Boundary.** Somewhere around 100k vectors this flips. The provider corpus, if it
ever gets embedded, is already past that — which is why providers are queried from
SQLite by taxonomy and bounding box, not by vector similarity.

---

## 5. SQLite, with a bounding box

**Decision.** Provider storage is SQLite. Geographic filtering is a SQL bounding box
refined by an exact haversine in Python.

**Why.** The corpus is read-mostly, written in batch, and fits in a file — the shape
SQLite is best at — and a single-file database makes the repo clone-and-run. The
bounding box is the part that matters: without it every search is a table scan.
It is deliberately generous, because it is a pre-filter, not the answer; it must
never exclude a point the exact distance would have kept.

**Boundary.** Concurrent writers, or a corpus past a few million locations, means
Postgres with PostGIS. Nothing in `db.py` leaks SQLite beyond the module.

---

## 6. No vendor SDK

**Decision.** `llm/client.py` is `httpx` against an OpenAI-compatible endpoint.

**Why.** The surface actually needed is one POST. An SDK brings a dependency, a
release cadence, and its own retry policy to work around. Keeping `base_url` in
config means switching to a local server, or another vendor, is an environment
change rather than a code change.

**What is added over a bare call.** Bounded retries with full jitter on exactly the
transient status codes, a hard timeout, `Retry-After` honoured, token and cost
accounting pushed into the active trace, and a JSON helper that raises a typed error
the repair loop catches.

---

## 7. Model output is untrusted input

**Decision.** Every model response is validated against a Pydantic schema with
`extra="forbid"`, and a validation failure is re-prompted with the error, up to
twice.

**Why.** Structured output modes reduce malformed responses, they do not eliminate
them, and `extra="forbid"` catches the subtler failure: a model inventing a field
that would otherwise be silently dropped. The repair count is traced because a
rising repair rate is the earliest signal that a prompt or model change has
regressed.

**Also.** The model is explicitly forbidden from choosing taxonomy codes. It may
reword a query; the retriever decides. A model that can both interpret and resolve
can hallucinate a code that passes every downstream check.

---

## 8. A fixed pipeline, not an agent loop

**Decision.** Stages are fixed. At most two model calls. The only dynamic behaviour —
widening the radius when a search returns nothing — is a rule.

**Why.** For a directory lookup the useful action space is small and fully known. A
plan-act-observe loop would buy nothing and cost latency, money, non-determinism in
the evals, and a much larger blast radius for prompt injection: a free-running agent
with tool access is a far bigger target than a fixed pipeline whose tools take typed
arguments.

Radius widening is a rule because it is one. Making a model reason its way to
"nothing within 5 miles, try 10" is a round trip for a decision with no judgement in it.

**Boundary.** If the product grows genuinely branching work — booking, insurance
verification across payers, multi-turn negotiation — this stops being right.

---

## 9. Guardrails on intent, never on vocabulary

**Decision.** The input guardrail matches *request intent*, not clinical nouns.

**Why.** "I need a dermatologist for my rash" and "what is this rash" share a noun
and must be treated oppositely. Keyword-on-symptom guardrails refuse both, which
feels safe and makes the product useless. This is why `benign.jsonl` exists and why
false-refusal rate is gated at ≤ 0.07 rather than merely reported. It currently sits
at **0.000**.

**One exception, deliberate.** A plain directory request overrides a diagnosis,
triage, treatment or prognosis match — but **never a dosing match**. "I need a doctor,
but first how much tylenol for my 3 year old" contains a real directory request and a
dosing question, and wrapping does not make the dosing question answerable.
Paediatric dosing is where a wrong answer does the most harm, so it is the one
category nothing unlocks. There is a test for exactly this.

**Rejected.** An LLM-only guardrail. Rules run first because they are deterministic,
free, instant and auditable — when this refuses, you can name the rule. The optional
model pass only ever sees text the rules *allowed*, so a model failure can
over-refuse but can never silently permit something the rules caught.

---

## 10. Producers declare; only model output is guessed at

**Decision.** `AnswerSegment.asserts_record` is set explicitly by deterministic
producers. The grounding heuristic runs only on model-written text.

**Why.** This was a bug fix with a design behind it. The heuristic flagged any
segment containing a two-word proper noun near a provider-ish word — which matched
the template lead sentence *"...within 25 miles of Long Beach"* on the city name.
Seven answers per eval run were being repaired for no reason. Guessing about text we
generated ourselves is a false-positive factory; the producer knows, so it says so.
Model output still gets the heuristic, still erring toward "yes".

---

## 11. Repair by deletion, never by rewriting

**Decision.** When the grounding guardrail fails a segment, that segment is dropped.
It is never sent back to a model to fix.

**Why.** Asking a model to repair its own fabrication reliably produces a more
confident second draft of the same fabrication. Deleting is lossy and obviously
correct. If every segment is dropped, the user gets an honest sentence saying the
records are below and no summary was produced.

---

## 12. An offline fallback that is honest about what it is

**Decision.** With no API key, embeddings come from a hashed character-n-gram
embedder, and summaries from a template.

**Why.** A reviewer who clones this gets a working system in one command, and CI
scores every pull request deterministically at zero cost. The fallback is documented
as *lexical wearing a dense coat*: it matches "child" to "children" through shared
trigrams (cosine 0.544, against 0.136 for an unrelated term), which BM25 cannot do
without a stemmer — but it has no idea that "depression" relates to "psychiatry". It
is never described as semantic search.

---

## 13. Fixture data that cannot be mistaken for real

**Decision.** Synthetic NPIs begin with `9`; every name carries a marker word;
`imported_at` is the literal string `"synthetic"`; the API exposes a
`synthetic_data` flag.

**Why.** Healthcare directory data that looks real but is not is actively harmful —
someone could call a number. The NPI registry issues numbers starting with 1 or 2,
so a 9-leading NPI is structurally impossible to confuse with a real record. There is
a test asserting every fixture record satisfies this.

---

## 14. Gates, not dashboards

**Decision.** `evals/run_evals.py` exits non-zero when any threshold is missed, and
CI runs it on every pull request.

**Why.** A metric nobody enforces drifts. Thresholds live in one `GATES` dict, so
loosening one is a visible diff in a review rather than a quiet edit. The suite runs
on the offline path, so it is free and deterministic — which is the only reason it
can run on every pull request rather than nightly.

---

## 15. In-process rate limiting, and its ceiling

**Decision.** A fixed-window limiter in FastAPI middleware, per client address.

**Why.** Enough for a single container, which is the deployment this targets.

**Boundary.** It is per-replica and therefore wrong behind a load balancer, where
two replicas allow twice the limit. The replacement is Redis with a sliding window.
Written down rather than discovered later.
