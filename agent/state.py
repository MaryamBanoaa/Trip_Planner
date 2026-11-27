"""Graph state and the structured-output schemas the LLM fills in."""

from __future__ import annotations

from typing import Annotated, Any, Optional

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field
from typing_extensions import TypedDict

# The five things we must know before planning.
REQUIRED_FIELDS: tuple[str, ...] = (
    "destination",
    "start_date",
    "num_days",
    "budget",
    "num_travellers",
)
OPTIONAL_FIELDS: tuple[str, ...] = ("currency", "special_requests")
TRIP_FIELDS: tuple[str, ...] = REQUIRED_FIELDS + OPTIONAL_FIELDS

FIELD_LABELS = {
    "destination": "where you'd like to go",
    "start_date": "when the trip starts",
    "num_days": "how many days you'll be away",
    "budget": "your total budget",
    "num_travellers": "how many people are travelling",
}

COST_CATEGORIES: tuple[str, ...] = (
    "accommodation",
    "food",
    "activities",
    "local_transport",
    "other",
)


def merge_stats(old: dict | None, new: dict | None) -> dict:
    """Reducer for per-run counters (LLM calls, tool calls, tokens).

    Nodes return increments, which are summed. The first node of every run sends
    ``{"reset": True, ...}`` so the counters describe the latest run only.
    """
    if not new:
        return dict(old or {})
    if new.get("reset"):
        return {k: v for k, v in new.items() if k != "reset"}
    merged = dict(old or {})
    for key, value in new.items():
        merged[key] = merged.get(key, 0) + value
    return merged


class TripState(TypedDict, total=False):
    # User-facing conversation, kept across turns by the checkpointer.
    messages: Annotated[list[AnyMessage], add_messages]
    # Planner scratchpad (tool calls + tool results). Reset for every new plan so
    # bulky tool output never leaks into the long-lived conversation history.
    planner_messages: Annotated[list[AnyMessage], add_messages]

    # Slots filled by the extraction step.
    destination: Optional[str]
    start_date: Optional[str]  # ISO date, YYYY-MM-DD
    num_days: Optional[int]
    budget: Optional[float]  # total for the whole group
    currency: Optional[str]
    num_travellers: Optional[int]
    special_requests: list[str]

    # field -> human-readable note, for anything we assumed instead of asking.
    assumptions: dict[str, str]
    clarification_attempts: int

    # Planning output and the budget loop.
    itinerary: Optional[str]
    cost_breakdown: Optional[dict[str, float]]
    total_cost: Optional[float]
    revision_count: int
    budget_status: Optional[str]  # within | revise | over | unchecked | unverified

    run_stats: Annotated[dict[str, Any], merge_stats]


class TripDetails(BaseModel):
    """Trip details the user has given so far. Use null for anything not stated."""

    destination: Optional[str] = Field(
        None, description="City or region the user wants to visit, e.g. 'Goa'."
    )
    start_date: Optional[str] = Field(
        None,
        description=(
            "Trip start date as YYYY-MM-DD. Resolve relative dates such as "
            "'next Friday' or '20th December' using today's date."
        ),
    )
    num_days: Optional[int] = Field(None, description="Length of the trip in days.")
    budget: Optional[float] = Field(
        None,
        description=(
            "TOTAL budget for the whole group as a plain number. If the user gives a "
            "per-person budget, multiply it by the number of travellers. '50k' = 50000."
        ),
    )
    currency: Optional[str] = Field(
        None,
        description="ISO 4217 code for the budget, e.g. INR, USD, EUR. '₹' or 'rupees' = INR, '$' = USD.",
    )
    num_travellers: Optional[int] = Field(
        None, description="Number of people travelling, including the user."
    )
    special_requests: Optional[list[str]] = Field(
        None,
        description=(
            "Every preference the user has mentioned so far, e.g. 'vegetarian food', "
            "'more beaches', 'no trekking'. Null if none."
        ),
    )


class CostBreakdown(BaseModel):
    """Estimated cost of the plan for the WHOLE group, per category."""

    accommodation: float = Field(0, description="Total hotel/stay cost for all nights and rooms.")
    food: float = Field(0, description="Total food and drink cost for the group.")
    activities: float = Field(0, description="Entry fees, tours and activities for the group.")
    local_transport: float = Field(0, description="Taxis, scooters, buses, transfers within the destination.")
    other: float = Field(0, description="Anything else: shopping, tips, miscellaneous.")
