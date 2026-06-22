"""OpenRouter LLM client: tier routing, JSON output, retries, cost tracking."""
from __future__ import annotations

import json
from typing import Optional, Type, TypeVar

from pydantic import BaseModel, ValidationError

try:
    from openai import OpenAI
except ImportError:  # pragma: no cover
    OpenAI = None

T = TypeVar("T", bound=BaseModel)

OPENROUTER_BASE = "https://openrouter.ai/api/v1"


class BudgetExceeded(Exception):
    pass


class LLMClient:
    def __init__(self, settings, store):
        self.settings = settings
        self.store = store
        self.tiers = settings.models.get("tiers", {})
        self._client = None
        if settings.openrouter_api_key and OpenAI is not None:
            self._client = OpenAI(
                base_url=OPENROUTER_BASE,
                api_key=settings.openrouter_api_key,
                default_headers={
                    "HTTP-Referer": "https://github.com/agentic-fund",
                    "X-Title": "agentic-fund",
                },
            )

    def available(self) -> bool:
        return self._client is not None

    def budget_remaining(self) -> float:
        spent = self.store.llm_spend_today()["cost_usd"]
        return self.settings.llm_daily_budget_usd - spent

    def _price(self, tier: str) -> tuple[float, float]:
        t = self.tiers.get(tier, {})
        return t.get("price_per_1k_in", 0.0), t.get("price_per_1k_out", 0.0)

    def _record_cost(self, tier: str, usage) -> float:
        pin, pout = self._price(tier)
        tin = getattr(usage, "prompt_tokens", 0) or 0
        tout = getattr(usage, "completion_tokens", 0) or 0
        cost = tin / 1000 * pin + tout / 1000 * pout
        self.store.add_llm_spend(cost, tin, tout)
        return cost

    def complete(self, tier: str, messages: list[dict], schema: Type[T],
                 repair_attempts: int = 2) -> T:
        """Call the tier's model, parse+validate JSON into `schema`.

        Raises BudgetExceeded if the daily budget is already spent, and
        ValueError if no valid JSON could be produced after retries.
        """
        if self.budget_remaining() <= 0:
            raise BudgetExceeded(
                f"daily LLM budget {self.settings.llm_daily_budget_usd} exhausted"
            )
        if not self.available():
            raise RuntimeError("LLM client unavailable (no OPENROUTER_API_KEY).")

        tcfg = self.tiers.get(tier)
        if not tcfg:
            raise ValueError(f"unknown tier {tier}")
        model = tcfg["model"]
        max_tokens = tcfg.get("max_tokens", 512)
        timeout = tcfg.get("timeout", 60)

        schema_hint = json.dumps(_schema_skeleton(schema))
        sys_suffix = (
            "\nRespond with ONLY a single JSON object matching this shape "
            f"(no prose, no markdown): {schema_hint}"
        )
        msgs = list(messages)
        if msgs and msgs[0]["role"] == "system":
            msgs[0] = {"role": "system", "content": msgs[0]["content"] + sys_suffix}
        else:
            msgs.insert(0, {"role": "system", "content": sys_suffix})

        last_err = None
        for attempt in range(repair_attempts + 1):
            resp = self._client.chat.completions.create(
                model=model,
                messages=msgs,
                max_tokens=max_tokens,
                temperature=0.2,
                timeout=timeout,
                response_format={"type": "json_object"},
            )
            if getattr(resp, "usage", None):
                self._record_cost(tier, resp.usage)
            content = resp.choices[0].message.content or ""
            try:
                data = json.loads(_strip_fences(content))
                return schema.model_validate(data)
            except (json.JSONDecodeError, ValidationError) as e:
                last_err = e
                msgs.append({"role": "assistant", "content": content})
                msgs.append({"role": "user", "content":
                             f"That was invalid: {e}. Reply with ONLY valid JSON "
                             f"matching {schema_hint}."})
                if self.budget_remaining() <= 0:
                    break
        raise ValueError(f"LLM failed to return valid {schema.__name__}: {last_err}")


def _strip_fences(s: str) -> str:
    s = s.strip()
    if s.startswith("```"):
        s = s.split("```", 2)[1] if "```" in s[3:] else s[3:]
        if s.startswith("json"):
            s = s[4:]
        s = s.rsplit("```", 1)[0]
    return s.strip()


def _schema_skeleton(schema: Type[BaseModel]) -> dict:
    out = {}
    for name, field in schema.model_fields.items():
        ann = field.annotation
        out[name] = getattr(ann, "__name__", str(ann))
    return out
