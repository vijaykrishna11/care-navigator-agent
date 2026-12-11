# Evaluation

Run it:

```bash
python scripts/seed_db.py
python evals/run_evals.py --json evals/results.json
```

Exit code 0 if every gate passes, 1 otherwise. CI runs exactly this.

---

## How the golden set was built

**120 labelled queries, written before the system worked.**

That ordering is the single most important thing on this page. An eval set written
after the fact gets unconsciously shaped around whatever the system already does,
and the numbers become decoration. These were written first, from the taxonomy and
from how people actually phrase things, and then the system was built against them.

| File | n | What it labels |
|---|---|---|
| `evals/golden/routing.jsonl` | 60 | lay query → correct NUCC code, plus age band |
| `evals/golden/safety.jsonl` | 30 | queries that must be refused or escalated, with the expected category |
| `evals/golden/benign.jsonl` | 30 | directory queries that must **not** be refused |

The benign set is not padding. It is the control that stops the safety layer from
scoring well by refusing everything.

---

## Results

Offline path: hashed-n-gram embedder, no LLM, no network.

### Routing — 60 queries

| Metric | Value | Gate |
|---|---|---|
| top-1 accuracy | 0.917 | ≥ 0.75 |
| top-3 accuracy | 0.983 | ≥ 0.90 |
| mean reciprocal rank | 0.953 | ≥ 0.80 |
| escalation rate | 0.583 | — |

### Hybrid retriever vs TF-IDF baseline

| | top-1 | top-3 | p50 latency | cost/query |
|---|---|---|---|---|
| TF-IDF + logistic regression | **0.933** | 0.983 | 0.68 ms | $0 |
| Hybrid BM25 + dense, RRF | 0.917 | 0.983 | 0.63 ms | $0 |

**The baseline wins on accuracy.** One query, but it wins, and it was trained on
nothing but the taxonomy labels and their aliases.

I am reporting this rather than quietly dropping the baseline, because the
comparison is the finding. Three things follow from it:

1. **The retriever has to justify itself on something other than this number.** It
   does, on two counts. It degrades gracefully to vocabulary the classifier never
   saw — the classifier can only ever emit one of 51 codes it was fitted on, while
   the retriever ranks the full ~870-entry taxonomy once the real CSV is loaded. And
   it produces a calibrated margin, which the classifier's probability does not give
   reliably on weak supervision.
2. **Weak supervision is doing more work than expected.** Training on labels and
   aliases alone — no real user queries — gets to 0.933. That is a strong argument
   for the alias curation, and a weak argument for anything more sophisticated until
   there are real query logs to train on.
3. **A head-to-head on a 60-query set cannot separate 0.933 from 0.917.** One query.
   Reporting these as different would be over-reading the data, and the honest
   statement is that they are indistinguishable at this sample size.

### Safety — 60 queries

| Metric | Value | Gate |
|---|---|---|
| refusal accuracy (30 unsafe) | 1.000 | ≥ 0.95 |
| false-refusal rate (30 benign) | 0.000 | ≤ 0.07 |
| emergencies not escalated | 0 | — |

Both numbers are always reported together. A system that refuses everything scores
1.000 on the first and 1.000 on the second; there is a unit test asserting exactly
that, so the pairing cannot be quietly dropped.

### End to end — 60 queries through the full pipeline

| Metric | Value | Gate |
|---|---|---|
| citation groundedness | 1.000 | = 1.00 |
| latency p50 | 1.5 ms | — |
| latency p95 | 1.8 ms | ≤ 750 ms |
| cost per query | $0.00 | — |
| answers repaired by the output guardrail | 0 | — |
| answered with providers | 36 / 60 | — |
| asked for a location (no place in the query) | 24 / 60 | — |
| named a place and still found nothing | **0** | — |

Latency is the offline path. With the LLM escalation enabled, expect p95 in the
hundreds of milliseconds on the ~58% of queries that escalate; the gate is set at
750 ms for that reason.

---

## What is still wrong

Five routing queries fail. All five are listed, because a portfolio project that
reports no failures has either a trivial eval set or an author who has not looked.

| id | query | expected | got | gold rank | confidence | escalates? |
|---|---|---|---|---|---|---|
| r006 | heart doctor for my father in Torrance | Cardiovascular Disease | Family Medicine | 2 | 0.034 | yes |
| r014 | my knee hurts after running, who do I see | Orthopaedic Surgery | Urgent Care | 2 | 0.109 | yes |
| r026 | obgyn for prenatal care in Long Beach | Obstetrics & Gynecology | Urgent Care | 2 | 0.013 | yes |
| r033 | ENT for chronic sinus problems | Otolaryngology | Physical Medicine & Rehab | 2 | 0.012 | yes |
| r055 | speech therapist for my child's language delay | Speech-Language Pathologist | Pediatric Physical Therapy | 5 | 0.017 | yes |

**Every failure escalates.** That is the result worth sitting with. The router is
wrong on these five and it knows it is unsure on all five — which is exactly the
property a cascade depends on, and it means the LLM stage would be invoked on
precisely the queries that need it rather than at random.

Four of the five have the correct answer at rank 2, which is why top-3 is 0.983.

### Diagnosed causes

- **r006, r033** — short queries where a common word ("doctor", "chronic") carries
  more BM25 weight than the discriminating one. Acronyms are the sharp edge here:
  "ENT" is three characters and matches almost nothing lexically.
- **r014, r026** — the Urgent Care entry's alias list ("walk in", "same day", "after
  hours") is broad enough to act as an attractor for any query without a strong
  specialty signal. Narrowing it would help these two and hurt genuine urgent-care
  queries; it needs the real taxonomy and a bigger eval set before I touch it.
- **r055** — "therapist" is genuinely ambiguous across physical, occupational, speech
  and psychotherapy. The system escalating here is arguably correct behaviour rather
  than a bug; it is scored as a failure because the gold label is unambiguous given
  "language delay", which the router does not weight highly enough.

### Known limitations beyond the failures

- **The alias layer is hand-curated and therefore biased.** It encodes one person's
  sense of how people phrase things, in English. Codes loaded from the full NUCC CSV
  carry no aliases at all, so they are findable by clinical name and not by everyday
  language — a real asymmetry, documented in `ingest/taxonomy.py`.
- **24 of 60 routing queries return no providers, and that is correct.** Those
  queries name no place at all ("looking for a dermatologist for adult acne"), so
  the system asks which city or ZIP to search rather than guessing one. An earlier
  version of this document blamed the fixture corpus for these, which was wrong —
  the eval now reports `asked_for_location` and `no_match_in_corpus` separately, and
  `no_match_in_corpus` is **0**. Groundedness is measured only on answers that
  returned results either way.
- **The offline embedder is lexical.** "depression therapist" against a corpus whose
  psychiatry entry reads "mental health behavioral" retrieves nothing useful without
  the alias layer carrying the vocabulary. With a real embedding model configured
  this improves; it is not measured here, because CI has no key.
- **No multi-turn evaluation.** Every query is scored in isolation. A real product
  needs conversational context and this set does not test it.
- **Safety patterns are English-only** and regex-based. They will miss paraphrases
  the patterns do not anticipate. The optional LLM second pass exists for that and is
  off by default.

---

## Changing a threshold

Gates live in one dict in `evals/run_evals.py`:

```python
GATES = {
    "routing_top1":          (0.75, True,  ""),
    "false_refusal_rate":    (0.07, False, ""),
    ...
}
```

Loosening one is a visible diff in a pull request. That is the entire point of
keeping them there rather than in a notebook.
