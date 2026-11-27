"""Creates the chat models for each role in the graph, with provider fallbacks."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.runnables import Runnable

from agent.state import CostBreakdown, TripDetails
from exception import ConfigError
from logger import get_logger

log = get_logger(__name__)

PROVIDER_KEYS = {"groq": "GROQ_API_KEY", "openai": "OPENAI_API_KEY"}


def _make_model(spec: dict | None) -> BaseChatModel | None:
    """Build one chat model, or return None if its API key isn't set."""
    if not spec:
        return None
    provider = spec["provider"]
    key_var = PROVIDER_KEYS.get(provider)
    if key_var is None:
        raise ConfigError(f"Unknown LLM provider: {provider}")
    api_key = os.getenv(key_var)
    if not api_key:
        return None
    common: dict[str, Any] = {
        "model": spec["model"],
        "temperature": spec.get("temperature", 0),
        "max_retries": spec.get("max_retries", 2),
        "timeout": spec.get("timeout", 60),
        "api_key": api_key,
    }
    if provider == "groq":
        from langchain_groq import ChatGroq

        return ChatGroq(**common)
    from langchain_openai import ChatOpenAI

    return ChatOpenAI(**common)


@dataclass
class PlannerModels:
    """Every LLM-backed runnable the graph needs. Tests swap in fakes."""

    extractor: Runnable      # -> {"raw": AIMessage, "parsed": TripDetails | None}
    question_writer: Runnable
    planner: Runnable        # tool-calling planner
    planner_final: Runnable  # same model, tools forbidden (forces a final answer)
    cost_extractor: Runnable  # -> {"raw": AIMessage, "parsed": CostBreakdown | None}
    chat: Runnable           # answers questions about an existing plan


class ModelLoader:
    def __init__(self, config: dict):
        self.config = config.get("llm", {})

    def _role(self, role: str) -> list[BaseChatModel]:
        cfg = self.config.get(role, {})
        models = [m for m in (_make_model(cfg.get("primary")), _make_model(cfg.get("fallback"))) if m]
        if not models:
            raise ConfigError(
                f"No LLM available for role '{role}'. Set GROQ_API_KEY and/or OPENAI_API_KEY."
            )
        log.info("LLM role %s: %s", role, " -> ".join(getattr(m, "model_name", None) or getattr(m, "model", "?") for m in models))
        return models

    @staticmethod
    def _chain(runnables: list[Runnable]) -> Runnable:
        primary, *rest = runnables
        return primary.with_fallbacks(rest) if rest else primary

    def planner_models(self, tools: list) -> PlannerModels:
        big = self._role("planner")
        fast = self._role("fast")

        def structured(schema):
            return self._chain([m.with_structured_output(schema, include_raw=True) for m in fast])

        return PlannerModels(
            extractor=structured(TripDetails),
            question_writer=self._chain(fast),
            planner=self._chain([m.bind_tools(tools) for m in big]),
            planner_final=self._chain([m.bind_tools(tools, tool_choice="none") for m in big]),
            cost_extractor=structured(CostBreakdown),
            chat=self._chain(big),
        )
