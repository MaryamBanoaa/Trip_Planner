"""End-to-end graph tests with fake LLMs. No network or API keys needed."""

import asyncio
from datetime import date, timedelta

from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from agent.agentic_workflow import GraphBuilder
from agent.nodes import PlannerSettings
from agent.state import CostBreakdown, TripDetails
from tools.expense_calculator_tool import make_calculator_tools
from utils.model_loader import PlannerModels

TODAY = date(2026, 11, 27)
START = (TODAY + timedelta(days=20)).isoformat()
FULL = dict(destination="Goa", start_date=START, num_days=5, budget=50000, currency="INR", num_travellers=4)


class Script:
    """Returns queued values in order; repeats the last one when the queue runs out."""

    def __init__(self, *items):
        self.items = list(items)
        self.calls = 0

    def __call__(self, _input):
        item = self.items[min(self.calls, len(self.items) - 1)]
        self.calls += 1
        return item() if callable(item) else item


def structured(obj):
    return {"raw": AIMessage("", usage_metadata={"input_tokens": 10, "output_tokens": 5, "total_tokens": 15}),
            "parsed": obj, "parsing_error": None}


def tool_call(name, args, call_id="call_1"):
    return AIMessage("", tool_calls=[{"name": name, "args": args, "id": call_id, "type": "tool_call"}])


def build(extractor, planner, costs, planner_final=None, chat=None, **settings):
    models = PlannerModels(
        extractor=RunnableLambda(extractor),
        question_writer=RunnableLambda(lambda _: AIMessage("Could you tell me your dates, budget and group size?")),
        planner=RunnableLambda(planner),
        planner_final=RunnableLambda(planner_final or (lambda _: AIMessage("Final plan (forced)"))),
        cost_extractor=RunnableLambda(costs),
        chat=RunnableLambda(chat or (lambda _: AIMessage("Light showers are possible on day 2."))),
    )
    builder = GraphBuilder(
        config={}, tools=make_calculator_tools(), models=models,
        settings=PlannerSettings(**settings), today_fn=lambda: TODAY,
    )
    return builder, builder.build()


def say(graph, builder, text, thread="t1"):
    return asyncio.run(graph.ainvoke({"messages": [("user", text)]}, builder.run_config(thread)))


def test_full_conversation_followup_plan_revise_question_and_change():
    extractor = Script(
        structured(TripDetails(destination="Goa")),
        structured(TripDetails(**FULL)),
        structured(TripDetails(**FULL)),                              # question: nothing changes
        structured(TripDetails(**{**FULL, "num_travellers": 6})),     # "make it 6 people"
    )
    planner = Script(
        tool_call("calculate_total_expense", {"costs": [40000, 20000]}),
        AIMessage("Plan v1"),
        AIMessage("Plan v2 (cheaper)"),
        AIMessage("Plan v3 for six"),
    )
    costs = Script(
        structured(CostBreakdown(accommodation=40000, food=20000)),  # 60k > 50k -> revise
        structured(CostBreakdown(accommodation=30000, food=15000)),  # 45k -> within
        structured(CostBreakdown(accommodation=30000, food=18000)),
    )
    builder, graph = build(extractor, planner, costs)

    s = say(graph, builder, "Plan a trip to Goa")
    assert s.get("itinerary") is None
    assert s["clarification_attempts"] == 1
    assert "dates" in s["messages"][-1].content

    s = say(graph, builder, "Starting in 20 days, 5 days, 4 of us, ₹50k total")
    assert s["budget_status"] == "within"
    assert s["revision_count"] == 1
    assert s["total_cost"] == 45000
    final = s["messages"][-1].content
    assert "Plan v2 (cheaper)" in final and "Within your budget" in final
    assert s["run_stats"]["tool_calls"] == 1
    # tool results stay in the scratchpad, not in the user-facing conversation
    assert all(m.type in ("human", "ai") for m in s["messages"])

    s = say(graph, builder, "Will it rain?")
    assert s["messages"][-1].content == "Light showers are possible on day 2."
    assert s["itinerary"] == "Plan v2 (cheaper)"  # no replan for a question

    s = say(graph, builder, "Actually make it 6 people")
    assert s["num_travellers"] == 6
    assert s["itinerary"] == "Plan v3 for six"
    assert s["revision_count"] == 0


def test_budget_loop_stops_after_max_revisions():
    planner = Script(AIMessage("Expensive plan"))
    costs = Script(structured(CostBreakdown(accommodation=90000)))
    builder, graph = build(Script(structured(TripDetails(**FULL))), planner, costs, max_budget_revisions=3)

    s = say(graph, builder, "plan it")
    assert s["revision_count"] == 3
    assert s["budget_status"] == "over"
    assert planner.calls == 4  # first draft + 3 revisions
    assert "over your budget" in s["messages"][-1].content


def test_defaults_after_max_followups():
    extractor = Script(structured(TripDetails(destination="Manali")))
    planner = Script(AIMessage("Manali plan"))
    costs = Script(structured(CostBreakdown(accommodation=10000)))
    builder, graph = build(extractor, planner, costs, max_followups=2)

    assert say(graph, builder, "I want to go to Manali").get("itinerary") is None
    assert say(graph, builder, "not sure").get("itinerary") is None
    s = say(graph, builder, "you decide")
    assert s["itinerary"] == "Manali plan"
    assert s["num_travellers"] == 2 and s["num_days"] == 3
    assert set(s["assumptions"]) == {"num_travellers", "num_days", "start_date", "budget"}
    assert s["budget_status"] == "unchecked"
    assert "Assumptions" in s["messages"][-1].content


def test_destination_is_never_defaulted():
    extractor = Script(structured(TripDetails(num_travellers=2)))
    builder, graph = build(extractor, Script(AIMessage("x")), Script(structured(CostBreakdown())), max_followups=1)
    for _ in range(3):
        s = say(graph, builder, "hmm")
        assert s.get("itinerary") is None


def test_tool_rounds_are_capped_per_attempt():
    planner = Script(lambda: tool_call("calculate_daily_budget", {"total_cost": 100, "days": 4}))
    final = Script(AIMessage("Forced final plan"))
    costs = Script(structured(CostBreakdown(accommodation=1000)))
    builder, graph = build(Script(structured(TripDetails(**FULL))), planner, costs,
                           planner_final=final, max_tool_rounds=3)

    s = say(graph, builder, "go")
    assert planner.calls == 3 and final.calls == 1
    assert s["itinerary"] == "Forced final plan"


def test_unparseable_costs_are_flagged_not_crashing():
    costs = Script({"raw": AIMessage(""), "parsed": None, "parsing_error": "bad json"})
    builder, graph = build(Script(structured(TripDetails(**FULL))), Script(AIMessage("Plan")), costs)
    s = say(graph, builder, "go")
    assert s["budget_status"] == "unverified"
    assert "double-check" in s["messages"][-1].content


def test_threads_are_isolated():
    extractor = Script(structured(TripDetails(destination="Goa")), structured(TripDetails()))
    builder, graph = build(extractor, Script(AIMessage("x")), Script(structured(CostBreakdown())))
    say(graph, builder, "Goa please", thread="a")
    s = say(graph, builder, "hello", thread="b")
    assert s.get("destination") is None
