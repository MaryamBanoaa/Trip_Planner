"""API tests: the real FastAPI app, with fake LLMs injected into the graph."""

import json

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage

import main
from tests.test_graph import FULL, Script, build, structured, tool_call
from agent.state import CostBreakdown, TripDetails


@pytest.fixture()
def client(monkeypatch):
    extractor = Script(structured(TripDetails(destination="Goa")), structured(TripDetails(**FULL)))
    planner = Script(tool_call("calculate_total_expense", {"costs": [1, 2]}), AIMessage("Goa plan"))
    costs = Script(structured(CostBreakdown(accommodation=30000)))
    builder, _ = build(extractor, planner, costs)
    monkeypatch.setattr(main, "GraphBuilder", lambda _config: builder)
    monkeypatch.delenv("DATABASE_URL", raising=False)
    with TestClient(main.app) as c:
        yield c


def test_chat_keeps_memory_between_turns(client):
    r1 = client.post("/chat", json={"message": "Goa trip"}).json()
    assert r1["trip"]["destination"] == "Goa"
    assert "budget" in r1["trip"]["missing"]

    r2 = client.post("/chat", json={"message": "5 days, 4 people, 50k", "thread_id": r1["thread_id"]}).json()
    assert r2["trip"]["has_itinerary"] and r2["trip"]["budget_status"] == "within"
    assert "Goa plan" in r2["reply"]
    assert r2["stats"]["tool_calls"] == 1

    trip = client.get(f"/trips/{r1['thread_id']}").json()
    assert trip["trip"]["num_travellers"] == 4


def test_stream_emits_status_and_final(client):
    tid = client.post("/chat", json={"message": "Goa trip"}).json()["thread_id"]
    with client.stream("POST", "/chat/stream", json={"message": "details", "thread_id": tid}) as r:
        events = [json.loads(line) for line in r.iter_lines() if line]
    kinds = [e["type"] for e in events]
    assert kinds[0] == "start" and kinds[-1] == "final"
    assert any(e.get("tools") for e in events if e["type"] == "status")
    assert events[-1]["trip"]["has_itinerary"]


def test_validation_and_unknown_thread(client):
    assert client.post("/chat", json={"message": ""}).status_code == 422
    assert client.get("/trips/does-not-exist").status_code == 404
    assert client.get("/health").json()["status"] == "ok"
