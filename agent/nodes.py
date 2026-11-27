"""Graph nodes and routing functions.

Flow for each user message:

    extract ──┬─► ask_followup ─► END          (details missing: ask, wait for the user)
              ├─► apply_defaults ─┐            (asked enough times: assume the rest)
              ├─► start_planning ◄┘
              │        ▼
              │     planner ◄──► tools          (ReAct loop, capped per attempt)
              │        ▼
              │   extract_costs ─► budget_check ──► planner   (over budget, revisions left)
              │                         └────────► finalize ─► END
              └─► respond ─► END                (plan exists, user asked a question)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Callable

from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    HumanMessage,
    RemoveMessage,
    SystemMessage,
)
from langgraph.graph.message import REMOVE_ALL_MESSAGES

from agent.state import (
    COST_CATEGORIES,
    FIELD_LABELS,
    REQUIRED_FIELDS,
    TRIP_FIELDS,
    TripDetails,
    TripState,
)
from logger import get_logger
from prompt_library import prompt as P
from utils.model_loader import PlannerModels
from utils.text import message_text, strip_think

log = get_logger(__name__)


# --------------------------------------------------------------------------- settings


@dataclass
class PlannerSettings:
    recursion_limit: int = 50
    max_tool_rounds: int = 4
    max_budget_revisions: int = 3
    budget_tolerance: float = 0.0
    max_followups: int = 2
    history_window: int = 8
    default_travellers: int = 2
    default_days: int = 3
    default_start_in_days: int = 14
    default_currency: str = "INR"

    @classmethod
    def from_config(cls, config: dict) -> "PlannerSettings":
        p = config.get("planner", {})
        d = p.get("defaults", {})
        base = cls()
        return cls(
            recursion_limit=int(p.get("recursion_limit", base.recursion_limit)),
            max_tool_rounds=int(p.get("max_tool_rounds", base.max_tool_rounds)),
            max_budget_revisions=int(p.get("max_budget_revisions", base.max_budget_revisions)),
            budget_tolerance=float(p.get("budget_tolerance", base.budget_tolerance)),
            max_followups=int(p.get("max_followups", base.max_followups)),
            history_window=int(p.get("history_window", base.history_window)),
            default_travellers=int(d.get("num_travellers", base.default_travellers)),
            default_days=int(d.get("num_days", base.default_days)),
            default_start_in_days=int(d.get("start_in_days", base.default_start_in_days)),
            default_currency=str(d.get("currency", base.default_currency)).upper(),
        )


# --------------------------------------------------------------------------- helpers


def current_details(state: TripState) -> dict:
    return {f: state.get(f) for f in TRIP_FIELDS}


def missing_fields(state: TripState) -> list[str]:
    """Required fields that are neither filled in nor covered by an assumption."""
    assumed = state.get("assumptions") or {}
    return [f for f in REQUIRED_FIELDS if state.get(f) is None and f not in assumed]


def normalise_details(parsed: TripDetails | None, today: date) -> dict:
    """Validate extracted values. Anything implausible becomes None, so we ask again instead of guessing."""
    if parsed is None:
        return {}
    out: dict = {}

    dest = (parsed.destination or "").strip()
    out["destination"] = dest if 2 <= len(dest) <= 100 else None

    try:
        start = date.fromisoformat((parsed.start_date or "").strip())
        out["start_date"] = start.isoformat() if today <= start <= today + timedelta(days=730) else None
    except ValueError:
        out["start_date"] = None

    out["num_days"] = parsed.num_days if parsed.num_days and 1 <= parsed.num_days <= 60 else None
    out["budget"] = float(parsed.budget) if parsed.budget and parsed.budget > 0 else None
    out["num_travellers"] = (
        parsed.num_travellers if parsed.num_travellers and 1 <= parsed.num_travellers <= 50 else None
    )
    cur = (parsed.currency or "").strip().upper()
    out["currency"] = cur if len(cur) == 3 and cur.isalpha() else None

    if parsed.special_requests is not None:
        seen: list[str] = []
        for item in parsed.special_requests:
            item = " ".join(str(item).split())
            if item and item.casefold() not in {s.casefold() for s in seen}:
                seen.append(item)
        out["special_requests"] = seen[:10]
    return out


def _same(field: str, old, new) -> bool:
    if old is None or new is None:
        return old == new
    if field == "destination":
        a, b = old.casefold(), new.casefold()
        return a == b or a in b or b in a  # "Goa" vs "Goa, India"
    if field == "budget":
        return abs(float(old) - float(new)) < 0.5
    if field == "special_requests":
        return [s.casefold() for s in old] == [s.casefold() for s in new]
    if isinstance(old, str) and isinstance(new, str):
        return old.casefold() == new.casefold()
    return old == new


def detail_changes(state: TripState, new: dict) -> dict:
    """Fields whose extracted value differs from what we already know."""
    known = current_details(state)
    return {
        k: v
        for k, v in new.items()
        if v is not None and not _same(k, known.get(k), v)
        and not (k == "special_requests" and not v and not known.get(k))
    }


def usage_stats(msg: AIMessage | None) -> dict:
    usage = getattr(msg, "usage_metadata", None) or {}
    return {
        "llm_calls": 1,
        "input_tokens": int(usage.get("input_tokens", 0) or 0),
        "output_tokens": int(usage.get("output_tokens", 0) or 0),
    }


def tool_rounds_since_last_human(messages: list[AnyMessage]) -> int:
    rounds = 0
    for msg in reversed(messages):
        if isinstance(msg, HumanMessage):
            break
        if isinstance(msg, AIMessage) and msg.tool_calls:
            rounds += 1
    return rounds


def _transcript(messages: list[AnyMessage], max_ai_chars: int = 400) -> str:
    """Compact conversation text for the small extraction model."""
    lines = []
    for m in messages:
        text = message_text(m.content)
        if isinstance(m, HumanMessage):
            lines.append(f"User: {text}")
        elif isinstance(m, AIMessage):
            short = text if len(text) <= max_ai_chars else text[:max_ai_chars] + " …"
            lines.append(f"Agent: {short}")
    return "\n".join(lines)


def fmt_money(amount: float, currency: str | None) -> str:
    return f"{amount:,.0f} {currency or ''}".strip()


# --------------------------------------------------------------------------- nodes


class TripPlannerNodes:
    def __init__(self, models: PlannerModels, settings: PlannerSettings, today_fn: Callable[[], date] = date.today):
        self.m = models
        self.s = settings
        self.today = today_fn

    # ---- 1. slot filling -------------------------------------------------------

    async def extract(self, state: TripState) -> dict:
        today = self.today()
        known = current_details(state)
        recent = state.get("messages", [])[-self.s.history_window:]
        result = await self.m.extractor.ainvoke(
            [
                SystemMessage(P.extraction_prompt(today, known)),
                HumanMessage(f"Conversation so far:\n{_transcript(recent)}"),
            ]
        )
        parsed = result.get("parsed") if isinstance(result, dict) else result
        if isinstance(result, dict) and result.get("parsing_error"):
            log.warning("Extraction parse error: %s", result["parsing_error"])
        changes = detail_changes(state, normalise_details(parsed, today))

        updates: dict = {
            **changes,
            "run_stats": {"reset": True, **usage_stats(result.get("raw") if isinstance(result, dict) else None)},
        }
        if changes:
            log.info("Trip details updated: %s", changes)
            assumptions = state.get("assumptions") or {}
            updates["assumptions"] = {k: v for k, v in assumptions.items() if k not in changes}
            if state.get("itinerary"):
                # Something the plan depends on changed, so replan from scratch.
                updates.update(itinerary=None, total_cost=None, cost_breakdown=None, budget_status=None, revision_count=0)
        return updates

    def route_after_extract(self, state: TripState) -> str:
        missing = missing_fields(state)
        if not missing:
            return "respond" if state.get("itinerary") else "start_planning"
        if "destination" in missing or state.get("clarification_attempts", 0) < self.s.max_followups:
            return "ask_followup"
        return "apply_defaults"

    async def ask_followup(self, state: TripState) -> dict:
        missing = missing_fields(state)
        labels = [FIELD_LABELS[f] for f in missing]
        known = {k: v for k, v in current_details(state).items() if v}
        stats: dict = {}
        try:
            reply = await self.m.question_writer.ainvoke([HumanMessage(P.followup_prompt(known, labels))])
            text = strip_think(message_text(reply.content))
            stats = usage_stats(reply)
        except Exception as exc:  # a canned question beats an error message
            log.warning("Follow-up writer failed (%s); using template", exc)
            text = ""
        if not text:
            text = "To plan your trip I still need to know " + ", ".join(labels) + "."
        return {
            "messages": [AIMessage(text)],
            "clarification_attempts": state.get("clarification_attempts", 0) + 1,
            "run_stats": stats,
        }

    def apply_defaults(self, state: TripState) -> dict:
        today = self.today()
        updates: dict = {}
        assumptions = dict(state.get("assumptions") or {})
        missing = missing_fields(state)
        if "num_travellers" in missing:
            updates["num_travellers"] = self.s.default_travellers
            assumptions["num_travellers"] = f"Assumed {self.s.default_travellers} travellers."
        if "num_days" in missing:
            updates["num_days"] = self.s.default_days
            assumptions["num_days"] = f"Assumed a {self.s.default_days}-day trip."
        if "start_date" in missing:
            start = today + timedelta(days=self.s.default_start_in_days)
            updates["start_date"] = start.isoformat()
            assumptions["start_date"] = f"Assumed the trip starts on {start.isoformat()}."
        if "budget" in missing:
            assumptions["budget"] = "No budget given, so this is a mid-range plan."
        updates["assumptions"] = assumptions
        return updates

    # ---- 2. planning -----------------------------------------------------------

    def start_planning(self, state: TripState) -> dict:
        details = current_details(state)
        details["currency"] = details.get("currency") or self.s.default_currency
        start = date.fromisoformat(details["start_date"])
        days = int(details["num_days"])
        end = start + timedelta(days=days - 1)
        nights = max(days - 1, 1)
        rooms = max(1, math.ceil(int(details["num_travellers"]) / 2))
        brief = P.planning_brief(details, end, nights, rooms, state.get("assumptions") or {})
        return {
            "planner_messages": [RemoveMessage(id=REMOVE_ALL_MESSAGES), HumanMessage(brief)],
            "currency": details["currency"],
            "revision_count": 0,
            "budget_status": None,
            "clarification_attempts": 0,
        }

    async def planner(self, state: TripState) -> dict:
        scratch = state.get("planner_messages", [])
        msgs: list[AnyMessage] = [SystemMessage(P.planner_system_prompt(self.today())), *scratch]
        if tool_rounds_since_last_human(scratch) >= self.s.max_tool_rounds:
            # Tool budget spent: force a final answer with tool calls disabled.
            msgs.append(HumanMessage("You have enough information. Don't call any more tools. Write the complete final plan now."))
            model = self.m.planner_final
        else:
            model = self.m.planner
        resp = await model.ainvoke(msgs)
        stats = usage_stats(resp)
        stats["tool_calls"] = len(resp.tool_calls or [])
        return {"planner_messages": [resp], "run_stats": stats}

    @staticmethod
    def route_after_planner(state: TripState) -> str:
        last = state["planner_messages"][-1]
        return "tools" if isinstance(last, AIMessage) and last.tool_calls else "extract_costs"

    async def extract_costs(self, state: TripState) -> dict:
        draft = strip_think(message_text(state["planner_messages"][-1].content))
        currency = state.get("currency") or self.s.default_currency
        breakdown, total, stats = None, None, {}
        try:
            result = await self.m.cost_extractor.ainvoke(
                [
                    SystemMessage(P.cost_extraction_prompt(currency, int(state.get("num_travellers") or 1))),
                    HumanMessage(draft),
                ]
            )
            stats = usage_stats(result.get("raw"))
            parsed = result.get("parsed")
            if parsed is not None:
                breakdown = {c: round(max(float(getattr(parsed, c) or 0), 0.0), 2) for c in COST_CATEGORIES}
                total = round(sum(breakdown.values()), 2)  # the sum is done in Python, not by the LLM
                if total == 0:
                    breakdown, total = None, None
        except Exception as exc:
            log.warning("Cost extraction failed: %s", exc)
        return {"itinerary": draft, "cost_breakdown": breakdown, "total_cost": total, "run_stats": stats}

    def budget_check(self, state: TripState) -> dict:
        budget, total = state.get("budget"), state.get("total_cost")
        revisions = state.get("revision_count", 0)
        if budget is None:
            return {"budget_status": "unchecked"}
        if total is None:
            return {"budget_status": "unverified"}
        if total <= budget * (1 + self.s.budget_tolerance):
            return {"budget_status": "within"}
        if revisions < self.s.max_budget_revisions:
            attempt = revisions + 1
            feedback = P.budget_feedback(
                total, budget, state.get("currency") or "", state.get("cost_breakdown") or {},
                attempt, self.s.max_budget_revisions,
            )
            log.info("Over budget (%.0f > %.0f); revision %d", total, budget, attempt)
            return {
                "budget_status": "revise",
                "revision_count": attempt,
                "planner_messages": [HumanMessage(feedback)],
            }
        return {"budget_status": "over"}

    @staticmethod
    def route_after_budget(state: TripState) -> str:
        return "planner" if state.get("budget_status") == "revise" else "finalize"

    def finalize(self, state: TripState) -> dict:
        text = (state.get("itinerary") or "").strip()
        summary = budget_summary(state)
        return {
            "messages": [AIMessage(f"{text}\n\n---\n\n{summary}" if summary else text)],
            "clarification_attempts": 0,
        }

    # ---- 3. questions about an existing plan -------------------------------

    async def respond(self, state: TripState) -> dict:
        details = current_details(state)
        recent = state.get("messages", [])[-self.s.history_window:]
        convo = [
            m if isinstance(m, HumanMessage) else AIMessage(message_text(m.content)[:500])
            for m in recent
            if isinstance(m, (HumanMessage, AIMessage))
        ]
        resp = await self.m.chat.ainvoke(
            [SystemMessage(P.respond_prompt(self.today(), details, state.get("itinerary") or "")), *convo]
        )
        return {"messages": [AIMessage(strip_think(message_text(resp.content)))], "run_stats": usage_stats(resp)}


def budget_summary(state: TripState) -> str:
    """Budget check section added to every plan. All the numbers here are computed in Python."""
    cur = state.get("currency")
    total, budget = state.get("total_cost"), state.get("budget")
    status = state.get("budget_status")
    days = state.get("num_days") or 1
    people = state.get("num_travellers") or 1
    lines = ["### Budget check"]

    breakdown = state.get("cost_breakdown")
    if breakdown and total is not None:
        lines += ["", "| Category | Cost |", "|---|---:|"]
        lines += [f"| {k.replace('_', ' ').capitalize()} | {fmt_money(v, cur)} |" for k, v in breakdown.items() if v]
        lines.append(f"| **Total** | **{fmt_money(total, cur)}** |")
        lines.append("")
        lines.append(f"Per person: {fmt_money(total / people, cur)} · Per day: {fmt_money(total / days, cur)}")

    revisions = state.get("revision_count", 0)
    revised = f" (revised {revisions} time{'s' if revisions != 1 else ''} to fit)" if revisions else ""
    if status == "within" and budget is not None and total is not None:
        lines.append(f"\nWithin your budget of {fmt_money(budget, cur)}, with {fmt_money(budget - total, cur)} to spare{revised}.")
    elif status == "over" and budget is not None and total is not None:
        top = max(breakdown, key=breakdown.get) if breakdown else None
        lines.append(
            f"\nStill {fmt_money(total - budget, cur)} over your budget of {fmt_money(budget, cur)} "
            f"after {revisions} revisions."
            + (f" The biggest cost is {top.replace('_', ' ')}, so that's the best place to cut." if top else "")
        )
    elif status == "unverified":
        lines.append("\nI couldn't verify the cost breakdown automatically, so please double-check the totals.")
    elif status == "unchecked":
        lines.append("\nNo budget was given, so this is priced as a mid-range trip.")

    assumptions = state.get("assumptions") or {}
    if assumptions:
        lines.append("\n**Assumptions:** " + " ".join(assumptions.values()) + " Tell me if any of these are wrong.")
    return "\n".join(lines) if len(lines) > 1 else ""
