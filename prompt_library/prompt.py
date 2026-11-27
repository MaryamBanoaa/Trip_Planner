"""Prompts for every LLM step in the graph.

Prompts are functions rather than format strings so the values they need are
explicit and nothing breaks on stray braces in user text.
"""

from __future__ import annotations

import json
from datetime import date


def extraction_prompt(today: date, known: dict) -> str:
    return f"""You extract trip-planning details from a conversation with a travel agent.
Today's date is {today.isoformat()} ({today.strftime('%A')}).

Details already known (may be null):
{json.dumps(known, ensure_ascii=False, default=str)}

Rules:
- Return the CURRENT value of every field after reading the whole conversation.
- Keep a known value unless the user's latest messages change it
  (e.g. "actually make it 4 people" changes num_travellers to 4).
- Never invent values. If something was never stated, return null.
- budget is the TOTAL for the whole group. Multiply a per-person budget by the number of travellers.
- Return start_date as YYYY-MM-DD. If the user gives a day and month without a year,
  pick the next future occurrence."""


def followup_prompt(known: dict, missing_labels: list[str]) -> str:
    return f"""You are a friendly travel agent collecting details before planning a trip.

Known so far: {json.dumps(known, ensure_ascii=False, default=str)}
Still needed: {", ".join(missing_labels)}

Write ONE short message (at most 3 sentences) that asks for all of the missing
details at once. Briefly acknowledge what you already know. Don't greet again,
don't plan the trip yet and don't list anything you already know as a question."""


def planner_system_prompt(today: date) -> str:
    return f"""You are an expert travel agent and expense planner. Today is {today.isoformat()}.

Use the tools for every fact. Don't rely on memory for weather, hotels, places or prices:
- get_weather_for_trip for the weather on the actual travel dates.
- search_hotels for current hotel options and nightly prices.
- search_attractions, search_restaurants, search_activities, search_transportation for places.
- convert_currency if any price is in a different currency from the budget.
- Use the calculator tools (estimate_hotel_cost, calculate_group_cost,
  calculate_total_expense, calculate_daily_budget) for ALL arithmetic. Never add up costs in your head.

Work efficiently: request independent tools together in a single step, and never call the
same tool twice with the same arguments.

The final answer must be Markdown with these sections:
## Trip summary
## Weather
## Where to stay   (2-3 options with price per night, and pick one for the cost breakdown)
## Day-by-day itinerary   (Day 1 ... Day N, morning / afternoon / evening, with approximate costs.
                           Include one or two off-beat picks, not just the famous sights.)
## Getting around
## Cost breakdown   (a table for the WHOLE group, in the budget currency, with the rows
                     Accommodation, Food, Activities, Local transport, Other, and Total)

Costs must cover every traveller and every night. The plan must fit within the budget."""


def planning_brief(details: dict, end_date: date, nights: int, rooms: int, assumptions: dict) -> str:
    budget = details.get("budget")
    currency = details.get("currency")
    budget_line = (
        f"Total budget: {budget:,.0f} {currency} for the whole group (hard limit)."
        if budget is not None
        else "No budget given: plan a comfortable mid-range trip and price everything."
    )
    requests_line = ", ".join(details.get("special_requests") or []) or "none"
    notes = "\n".join(f"- {v}" for v in assumptions.values()) or "- none"
    return f"""Plan this trip:
- Destination: {details['destination']}
- Dates: {details['start_date']} to {end_date.isoformat()} ({details['num_days']} days, {nights} nights)
- Travellers: {details['num_travellers']} (assume {rooms} room(s))
- {budget_line}
- All prices in: {currency}
- Special requests: {requests_line}
Assumptions made on the user's behalf (mention them in the summary):
{notes}"""


def budget_feedback(total: float, budget: float, currency: str, breakdown: dict, attempt: int, max_attempts: int) -> str:
    over = total - budget
    lines = "\n".join(f"- {k.replace('_', ' ')}: {v:,.0f} {currency}" for k, v in breakdown.items())
    return f"""BUDGET CHECK FAILED (revision {attempt} of {max_attempts}).
Your plan costs {total:,.0f} {currency}, but the budget is {budget:,.0f} {currency}:
that's {over:,.0f} {currency} ({over / budget:.0%}) over.

Current breakdown:
{lines}

Revise the plan so the total fits within the budget. Cut the largest categories first:
cheaper accommodation, free sights instead of paid activities, cheaper local transport,
budget-friendly food. Use search tools again only if you need cheaper options, and
recompute the totals with the calculator tools. Return the COMPLETE revised plan in the same format."""


def cost_extraction_prompt(currency: str, travellers: int) -> str:
    return f"""Extract the cost breakdown from this travel plan.
Return the TOTAL for the whole group ({travellers} travellers) for each category, in {currency}.
Use the plan's own cost breakdown table when there is one. If a category has a range,
use the upper end. Use 0 for categories the plan doesn't mention."""


def respond_prompt(today: date, details: dict, itinerary: str) -> str:
    return f"""You are the travel agent who made the trip plan below. Today is {today.isoformat()}.
Answer the user's latest message helpfully and briefly, using the plan and the trip details.
Don't rewrite the whole plan. If they ask for something the plan doesn't cover, say so honestly.

Trip details: {json.dumps(details, ensure_ascii=False, default=str)}

Current plan:
{itinerary}"""
