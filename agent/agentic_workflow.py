"""Builds the LangGraph trip-planning workflow."""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from datetime import date
from typing import AsyncIterator, Callable

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import ToolNode
from langgraph.types import RetryPolicy

from agent.nodes import PlannerSettings, TripPlannerNodes
from agent.state import TripState
from logger import get_logger
from utils.config_loader import load_config
from utils.model_loader import ModelLoader, PlannerModels

log = get_logger(__name__)

# LLM nodes retry on transient provider errors (timeouts, 5xx). Tool failures are
# handled differently: HTTP retries with backoff in utils/http.py, then the error
# goes back to the planner as a tool message so it can try another source.
LLM_RETRY = RetryPolicy(max_attempts=3, initial_interval=1.0)


class GraphBuilder:
    def __init__(
        self,
        config: dict | None = None,
        *,
        tools: list | None = None,
        models: PlannerModels | None = None,
        settings: PlannerSettings | None = None,
        today_fn: Callable[[], date] = date.today,
    ):
        self.config = config if config is not None else load_config()
        self.settings = settings or PlannerSettings.from_config(self.config)
        self.services = None
        if tools is None:
            from tools import build_tools
            from utils.services import build_services

            self.services = build_services(self.config)
            tools = build_tools(self.services)
        self.tools = tools
        self.models = models or ModelLoader(self.config).planner_models(self.tools)
        self.nodes = TripPlannerNodes(self.models, self.settings, today_fn)

    def build(self, checkpointer: BaseCheckpointSaver | None = None) -> CompiledStateGraph:
        n = self.nodes
        g = StateGraph(TripState)

        g.add_node("extract", n.extract, retry_policy=LLM_RETRY)
        g.add_node("ask_followup", n.ask_followup)
        g.add_node("apply_defaults", n.apply_defaults)
        g.add_node("start_planning", n.start_planning)
        g.add_node("planner", n.planner, retry_policy=LLM_RETRY)
        g.add_node("tools", ToolNode(self.tools, messages_key="planner_messages"))
        g.add_node("extract_costs", n.extract_costs)
        g.add_node("budget_check", n.budget_check)
        g.add_node("finalize", n.finalize)
        g.add_node("respond", n.respond, retry_policy=LLM_RETRY)

        g.add_edge(START, "extract")
        g.add_conditional_edges(
            "extract",
            n.route_after_extract,
            ["ask_followup", "apply_defaults", "start_planning", "respond"],
        )
        g.add_edge("ask_followup", END)
        g.add_edge("apply_defaults", "start_planning")
        g.add_edge("start_planning", "planner")
        g.add_conditional_edges("planner", n.route_after_planner, ["tools", "extract_costs"])
        g.add_edge("tools", "planner")
        g.add_edge("extract_costs", "budget_check")
        g.add_conditional_edges("budget_check", n.route_after_budget, ["planner", "finalize"])
        g.add_edge("finalize", END)
        g.add_edge("respond", END)

        return g.compile(checkpointer=checkpointer or InMemorySaver())

    def run_config(self, thread_id: str) -> dict:
        return {"configurable": {"thread_id": thread_id}, "recursion_limit": self.settings.recursion_limit}


@asynccontextmanager
async def open_checkpointer(database_url: str | None = None) -> AsyncIterator[BaseCheckpointSaver]:
    """Postgres checkpointer with a connection pool when DATABASE_URL is set, otherwise in-memory.

    In-memory is fine for development, but conversations are lost on restart and
    aren't shared between workers.
    """
    database_url = database_url or os.getenv("DATABASE_URL")
    if not database_url:
        log.warning("DATABASE_URL not set: using in-memory checkpointer (conversations are lost on restart)")
        yield InMemorySaver()
        return

    from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
    from psycopg.rows import dict_row
    from psycopg_pool import AsyncConnectionPool

    async with AsyncConnectionPool(
        conninfo=database_url,
        max_size=int(os.getenv("DB_POOL_SIZE", "10")),
        kwargs={"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row},
        open=False,
    ) as pool:
        saver = AsyncPostgresSaver(pool)
        await saver.setup()  # creates the checkpoint tables on first run
        log.info("Using Postgres checkpointer")
        yield saver
