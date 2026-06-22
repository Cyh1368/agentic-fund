"""BaseAgent: focused system prompt, declared schema, no venue creds."""
from __future__ import annotations

from typing import Type

from pydantic import BaseModel


class BaseAgent:
    name = "base"
    tier = "mid"
    system_prompt = "You are a careful financial analysis agent."
    output_schema: Type[BaseModel] = BaseModel
    # Optional callable(agent_name, messages, context) set by the orchestrator to
    # persist the exact prompt this agent was given, for operator inspection.
    recorder = None

    def __init__(self, llm):
        self.llm = llm  # agents only get the LLM client, never venue credentials

    def build_messages(self, context: dict) -> list[dict]:
        raise NotImplementedError

    def run(self, context: dict):
        messages = [{"role": "system", "content": self.system_prompt}]
        messages.extend(self.build_messages(context))
        if self.recorder is not None:
            try:
                self.recorder(self.name, messages, context)
            except Exception:  # noqa: BLE001 — capturing context must never break a cycle
                pass
        return self.llm.complete(self.tier, messages, self.output_schema)
