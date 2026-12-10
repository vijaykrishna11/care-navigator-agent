"""Per-model token pricing, in USD per million tokens.

Hard-coded rather than fetched, because pricing changes are a deliberate
decision to re-make, not something that should shift under a running eval. A
model missing from this table raises rather than defaulting to zero -- a silent
zero would make the cost metric quietly wrong, which is worse than a crash.

Verify against your provider's current pricing page before trusting the
absolute numbers; the *relative* comparison between the cascade and the
LLM-only baseline is what the evaluation actually rests on.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelPricing:
    prompt_per_mtok: float
    completion_per_mtok: float

    def cost(self, prompt_tokens: int, completion_tokens: int) -> float:
        return (
            prompt_tokens * self.prompt_per_mtok / 1_000_000
            + completion_tokens * self.completion_per_mtok / 1_000_000
        )


PRICING: dict[str, ModelPricing] = {
    "gpt-4o-mini": ModelPricing(0.15, 0.60),
    "gpt-4o": ModelPricing(2.50, 10.00),
    "gpt-4.1-mini": ModelPricing(0.40, 1.60),
    "claude-haiku-4-5": ModelPricing(1.00, 5.00),
    "claude-sonnet-4-5": ModelPricing(3.00, 15.00),
    "text-embedding-3-small": ModelPricing(0.02, 0.0),
    "text-embedding-3-large": ModelPricing(0.13, 0.0),
    # The offline fallback costs nothing and is priced accordingly, so eval
    # runs in CI report a real zero rather than an absent number.
    "hashing-3gram-256d": ModelPricing(0.0, 0.0),
}


class UnknownModelError(KeyError):
    pass


def cost_of(model: str, prompt_tokens: int, completion_tokens: int = 0) -> float:
    pricing = PRICING.get(model)
    if pricing is None:
        raise UnknownModelError(
            f"no pricing for {model!r}. Add it to PRICING rather than letting "
            f"cost silently report as zero."
        )
    return pricing.cost(prompt_tokens, completion_tokens)
