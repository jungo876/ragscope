"""Claude client helpers: structured-output calls, refusal fallbacks and cost accounting."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import TypeVar

from pydantic import BaseModel

FALLBACK_BETA = "server-side-fallback-2026-07-01"
FALLBACK_MODELS = {"claude-opus-5-5", "claude-opus-5", "claude-fable-5-2", "claude-fable-5-1", "claude-sonnet-5-5"}

# Approximate USD per 1M tokens (input, output). Check the pricing page before quoting.
PRICES = {
    "claude-fable-5-2": (8.00, 40.00),
    "claude-opus-5-5": (4.00, 20.00),
    "claude-opus-5": (5.00, 25.00),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-haiku-5-5": (0.10, 0.50),
}

T = TypeVar("T", bound=BaseModel)


class LLMRefusal(RuntimeError):
    pass


@dataclass
class LLMResult:
    parsed: BaseModel
    input_tokens: int
    output_tokens: int
    cost_usd: float
    model: str


def cost(model: str, input_tokens: int, output_tokens: int) -> float:
    p_in, p_out = PRICES.get(model, PRICES["claude-opus-5-5"])
    return (input_tokens * p_in + output_tokens * p_out) / 1e6


@lru_cache(maxsize=1)
def get_client():
    import anthropic

    return anthropic.Anthropic(max_retries=3)


def structured_call(*, model: str, effort: str, system: str, user: str, schema: type[T],
                    max_tokens: int = 16000, client=None) -> LLMResult:
    """One Messages API call whose reply is validated against a Pydantic schema."""
    client = client or get_client()
    kwargs = dict(model=model, max_tokens=max_tokens, system=system,
                  messages=[{"role": "user", "content": user}],
                  output_config={"effort": effort}, output_format=schema)
    if model in FALLBACK_MODELS:
        # if a safety classifier declines, the API retries on a fallback model in the same call
        resp = client.beta.messages.parse(betas=[FALLBACK_BETA], fallbacks="default", **kwargs)
    else:
        resp = client.messages.parse(**kwargs)

    if resp.stop_reason == "refusal":
        details = getattr(resp, "stop_details", None)
        raise LLMRefusal(getattr(details, "explanation", None) or "the model declined this request")
    if resp.stop_reason == "max_tokens" or resp.parsed_output is None:
        raise RuntimeError(f"no structured output (stop_reason={resp.stop_reason})")

    u = resp.usage
    inp = (u.input_tokens or 0) + (getattr(u, "cache_read_input_tokens", 0) or 0) \
        + (getattr(u, "cache_creation_input_tokens", 0) or 0)
    served_by = getattr(resp, "model", None) or model
    return LLMResult(resp.parsed_output, inp, u.output_tokens or 0, cost(served_by, inp, u.output_tokens or 0), served_by)
