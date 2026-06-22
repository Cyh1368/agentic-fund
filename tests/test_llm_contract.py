"""LLM contract: complete() validates/repairs JSON into the agent schemas.

We drive the real LLMClient.complete() parsing/validation/repair logic with a
fake OpenAI-compatible client (no network, no tokens). This exercises the
contract code (JSON parse, schema validation, repair retry, cost tracking),
not a mock of the schema itself.
"""
import types

import pytest

from src.agents.llm import LLMClient
from src.core.schemas import ResearchResult, CriticResult
from src.data.store import Store


class _Msg:
    def __init__(self, content):
        self.message = types.SimpleNamespace(content=content)


class _Usage:
    prompt_tokens = 10
    completion_tokens = 20


class _Resp:
    def __init__(self, content):
        self.choices = [_Msg(content)]
        self.usage = _Usage()


class FakeOpenAI:
    """Returns queued responses in order."""
    def __init__(self, responses):
        self._responses = list(responses)
        self.chat = types.SimpleNamespace(
            completions=types.SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        return _Resp(self._responses.pop(0))


def make_client(tmp_path, responses):
    settings = types.SimpleNamespace(
        openrouter_api_key="test",
        llm_daily_budget_usd=1.0,
        models={"tiers": {"mid": {"model": "x", "max_tokens": 100,
                                  "price_per_1k_in": 0.001, "price_per_1k_out": 0.002,
                                  "timeout": 5}}},
    )
    store = Store(str(tmp_path / "t.db"))
    store.init_db()
    c = LLMClient(settings, store)
    c._client = FakeOpenAI(responses)
    return c, store


def test_valid_json_parsed(tmp_path):
    c, store = make_client(tmp_path, [
        '{"prob_estimate": 0.6, "confidence": 0.7, "rationale": "x", "key_evidence": ["a"]}'
    ])
    out = c.complete("mid", [{"role": "user", "content": "hi"}], ResearchResult)
    assert isinstance(out, ResearchResult)
    assert out.prob_estimate == 0.6
    assert store.llm_spend_today()["cost_usd"] > 0  # cost tracked


def test_repair_on_invalid_then_valid(tmp_path):
    c, store = make_client(tmp_path, [
        "not json at all",
        '{"verdict": "support", "disconfirming_points": [], "adjusted_prob": null, "is_already_priced": false}',
    ])
    out = c.complete("mid", [{"role": "user", "content": "hi"}], CriticResult)
    assert out.verdict == "support"


def test_gives_up_after_retries(tmp_path):
    c, store = make_client(tmp_path, ["bad", "still bad", "nope"])
    with pytest.raises(ValueError):
        c.complete("mid", [{"role": "user", "content": "hi"}], ResearchResult,
                   repair_attempts=2)


def test_budget_exceeded_blocks_call(tmp_path):
    from src.agents.llm import BudgetExceeded
    c, store = make_client(tmp_path, ['{"prob_estimate":0.5,"confidence":0.5,"rationale":"x","key_evidence":[]}'])
    store.add_llm_spend(2.0, 100, 100)  # over the 1.0 budget
    with pytest.raises(BudgetExceeded):
        c.complete("mid", [{"role": "user", "content": "hi"}], ResearchResult)
