"""BaseAgent: focused system prompt, declared schema, no venue creds."""
from __future__ import annotations

from typing import Type

from pydantic import BaseModel


class BaseAgent:
    name = "base"
    tier = "mid"
    system_prompt = "You are a careful financial analysis agent."
    output_schema: Type[BaseModel] = BaseModel

    def __init__(self, llm):
        self.llm = llm  # agents only get the LLM client, never venue credentials

    def build_messages(self, context: dict) -> list[dict]:
        raise NotImplementedError

    def run(self, context: dict):
        messages = [{"role": "system", "content": self.system_prompt}]
        messages.extend(self.build_messages(context))
        return self.llm.complete(self.tier, messages, self.output_schema)
