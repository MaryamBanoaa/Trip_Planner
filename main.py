"""FastAPI backend for the trip planner.

Endpoints:
  POST /chat         one turn, returns the reply when the turn is finished
  POST /chat/stream  one turn, streams progress, draft tokens and the final reply as NDJSON
  GET  /trips/{id}   current trip details for a conversation
  GET  /health
"""

from __future__ import annotations

import json
import os
import time
import uuid
from contextlib import asynccontextmanager

from dotenv import load_dotenv

load_dotenv()

from fastapi import FastAPI, HTTPException, Request  # noqa: E402
from fastapi.middleware.cors import CORSMiddleware  # noqa: E402
from fastapi.responses import StreamingResponse  # noqa: E402
from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage  # noqa: E402
from langgraph.errors import GraphRecursionError  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402
from slowapi import Limiter, _rate_limit_exceeded_handler  # noqa: E402
from slowapi.errors import RateLimitExceeded  # noqa: E402
from slowapi.util import get_remote_address  # noqa: E402

from agent.agentic_workflow import GraphBuilder, open_checkpointer  # noqa: E402
from agent.nodes import missing_fields  # noqa: E402
from agent.state import TRIP_FIELDS  # noqa: E402
from logger import get_logger  # noqa: E402
from utils.config_loader import load_config  # noqa: E402
from utils.text import message_text  # noqa: E402

log = get_logger("api")
CONFIG = load_config()
RATE_LIMIT = os.getenv("RATE_LIMIT", CONFIG.get("api", {}).get("rate_limit", "20/minute"))

NODE_STATUS = {
    "extract": "Reading your trip details…",
    "ask_followup": "Writing a follow-up question…",
    "apply_defaults": "Filling in sensible defaults…",
    "start_planning": "Starting your plan…",
    "planner": "Planning your itinerary…",
    "tools": "Got live data, continuing…",
    "extract_costs": "Adding up the costs…",
    "budget_check": "Checking the plan against your budget…",
    "finalize": "Finishing up…",
    "respond": "Answering…",
}
TOOL_LABELS = {
    "get_weather_for_trip": "weather for your dates",
    "search_hotels": "hotel prices",
    "search_attractions": "attractions",
    "search_restaurants": "restaurants",
    "search_activities": "activities",
    "search_transportation": "local transport",
    "convert_currency": "exchange rates",
}
STREAMED_NODES = {"planner", "respond", "ask_followup"}


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Build the graph once at startup, not on every request.
    async with open_checkpointer() as checkpointer:
        builder = GraphBuilder(CONFIG)
        app.state.builder = builder
        app.state.graph = builder.build(checkpointer)
        log.info("Trip planner ready")
        yield


limiter = Limiter(key_func=get_remote_address)
app = FastAPI(title="AI Trip Planner", version="0.2.0", lifespan=lifespan)
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in os.getenv("ALLOWED_ORIGINS", "http://localhost:8501").split(",") if o.strip()],
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=2000)
    thread_id: str | None = Field(None, max_length=100, description="Conversation id; omit to start a new trip.")


class ChatResponse(BaseModel):
    thread_id: str
    reply: str
    trip: dict
    stats: dict


def trip_summary(values: dict) -> dict:
    return {
        **{f: values.get(f) for f in TRIP_FIELDS},
        "missing": missing_fields(values),
        "assumptions": values.get("assumptions") or {},
        "has_itinerary": bool(values.get("itinerary")),
        "total_cost": values.get("total_cost"),
        "cost_breakdown": values.get("cost_breakdown"),
        "budget_status": values.get("budget_status"),
        "revision_count": values.get("revision_count", 0),
    }


def last_reply(values: dict) -> str:
    for msg in reversed(values.get("messages", [])):
        if isinstance(msg, AIMessage):
            return message_text(msg.content)
    return ""


def _turn(request: Request, body: ChatRequest) -> tuple[str, dict, dict]:
    thread_id = body.thread_id or str(uuid.uuid4())
    config = request.app.state.builder.run_config(thread_id)
    return thread_id, {"messages": [HumanMessage(body.message)]}, config


@app.post("/chat", response_model=ChatResponse)
@limiter.limit(RATE_LIMIT)
async def chat(request: Request, body: ChatRequest) -> ChatResponse:
    thread_id, inputs, config = _turn(request, body)
    started = time.perf_counter()
    try:
        values = await request.app.state.graph.ainvoke(inputs, config)
    except GraphRecursionError:
        log.error("Recursion limit hit for thread %s", thread_id)
        raise HTTPException(status_code=500, detail="Planning took too many steps. Please try rephrasing your request.")
    except Exception:
        log.exception("Planning failed for thread %s", thread_id)
        raise HTTPException(status_code=500, detail="Something went wrong while planning. Please try again.")
    stats = {**(values.get("run_stats") or {}), "latency_s": round(time.perf_counter() - started, 2)}
    log.info("thread=%s stats=%s", thread_id, stats)
    return ChatResponse(thread_id=thread_id, reply=last_reply(values), trip=trip_summary(values), stats=stats)


@app.post("/chat/stream")
@limiter.limit(RATE_LIMIT)
async def chat_stream(request: Request, body: ChatRequest) -> StreamingResponse:
    thread_id, inputs, config = _turn(request, body)
    graph = request.app.state.graph

    def event(kind: str, **data) -> str:
        return json.dumps({"type": kind, **data}, ensure_ascii=False) + "\n"

    async def events():
        started = time.perf_counter()
        yield event("start", thread_id=thread_id)
        try:
            async for mode, chunk in graph.astream(inputs, config, stream_mode=["updates", "messages"]):
                if mode == "messages":
                    msg, meta = chunk
                    if (
                        isinstance(msg, AIMessageChunk)
                        and meta.get("langgraph_node") in STREAMED_NODES
                        and not msg.tool_call_chunks
                    ):
                        text = message_text(msg.content)
                        if text:
                            yield event("token", node=meta["langgraph_node"], text=text)
                    continue

                for node, update in (chunk or {}).items():
                    update = update or {}
                    if node == "planner":
                        msgs = update.get("planner_messages") or []
                        calls = msgs[-1].tool_calls if msgs and isinstance(msgs[-1], AIMessage) else []
                        if calls:
                            labels = sorted({TOOL_LABELS.get(c["name"], "calculations") for c in calls})
                            yield event("status", node=node, tools=labels, text="Looking up " + ", ".join(labels) + "…")
                            continue
                    if node == "budget_check" and update.get("budget_status") == "revise":
                        yield event(
                            "revising",
                            text=f"Plan is over budget, so I'm revising it (attempt {update['revision_count']})…",
                        )
                        continue
                    if node in NODE_STATUS:
                        yield event("status", node=node, text=NODE_STATUS[node])

            snapshot = await graph.aget_state(config)
            values = snapshot.values
            stats = {**(values.get("run_stats") or {}), "latency_s": round(time.perf_counter() - started, 2)}
            log.info("thread=%s stats=%s", thread_id, stats)
            yield event("final", thread_id=thread_id, reply=last_reply(values), trip=trip_summary(values), stats=stats)
        except GraphRecursionError:
            log.error("Recursion limit hit for thread %s", thread_id)
            yield event("error", message="Planning took too many steps. Please try rephrasing your request.")
        except Exception:
            log.exception("Streaming failed for thread %s", thread_id)
            yield event("error", message="Something went wrong while planning. Please try again.")

    return StreamingResponse(events(), media_type="application/x-ndjson")


@app.get("/trips/{thread_id}")
async def get_trip(request: Request, thread_id: str) -> dict:
    snapshot = await request.app.state.graph.aget_state(request.app.state.builder.run_config(thread_id))
    if not snapshot.values:
        raise HTTPException(status_code=404, detail="No conversation with that id.")
    return {"thread_id": thread_id, "trip": trip_summary(snapshot.values), "reply": last_reply(snapshot.values)}


@app.get("/health")
async def health(request: Request) -> dict:
    services = getattr(request.app.state.builder, "services", None)
    return {"status": "ok", "cache": services.cache.stats if services else None}
