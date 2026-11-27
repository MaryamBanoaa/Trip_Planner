# AI Trip Planner

A conversational travel agent built with **LangChain** and **LangGraph**. It asks follow-up
questions until it knows your destination, dates, trip length, budget and group size. It
remembers the conversation across messages, plans with live data, and checks its own plan
against your budget before you see it.

```
You:   Plan a trip to Goa
Agent: Goa sounds great! When are you going, for how many days, how many of you, and what's the total budget?
You:   4 of us, 5 days from 20 Dec, around ₹80k
Agent: [streams a day-by-day plan: weather for those dates, hotels with nightly prices,
        attractions, food, transport, and a cost table that adds up to ₹80k or less]
You:   Actually make it 6 people
Agent: [replans for 6]
You:   Will it rain on day 2?
Agent: [answers from the plan, with no replanning]
```

## How it works

```mermaid
flowchart TD
    START([user message]) --> extract[extract<br/><small>fast LLM → TripState</small>]
    extract -->|details missing| ask[ask_followup] --> END1([wait for user])
    extract -->|asked twice already| defaults[apply_defaults]
    extract -->|complete| start[start_planning]
    extract -->|plan exists, no changes| respond[respond] --> END2([reply])
    defaults --> start --> planner[planner<br/><small>ReAct agent</small>]
    planner <-->|tool calls| tools[[tools<br/><small>weather · hotels · places · calculator · FX</small>]]
    planner -->|draft| costs[extract_costs<br/><small>LLM extracts, Python sums</small>]
    costs --> budget{budget_check}
    budget -->|over budget, revisions left| planner
    budget -->|within budget / out of revisions| final[finalize] --> END3([plan])
```

The conversation state is saved after every step by a LangGraph **checkpointer**, keyed by
`thread_id`: Postgres in production, in-memory in development.

### Design decisions

| Decision | Why |
|---|---|
| **Typed `TripState` + slot filling** instead of one big prompt | Users rarely give every detail at once. Explicit slots make "what's still missing?" a lookup instead of an LLM guess, and let "make it 4 people" update a single field. |
| **Two message channels** | `messages` holds only the user-facing conversation. Tool calls and results go to `planner_messages`, which is reset for each plan, so long chats don't fill the context with old tool output. |
| **Budget check loop** | The LLM writes the plan, a small model extracts the line items, and **Python** adds them up. If the total is over budget, the overage and breakdown go back to the planner (at most 3 times). Then it returns the closest plan with an honest note. |
| **Calculator tools** | LLMs make arithmetic mistakes. All cost maths is done in code. |
| **Two model sizes** | Extraction, follow-up questions and cost extraction use `llama-3.1-8b-instant`, and only the planner uses the 70B model. That's much cheaper on tokens and on free-tier rate limits. |
| **Fallbacks everywhere** | Google Places → Tavily web search. Groq → OpenAI. Nominatim → Open-Meteo geocoding. HTTP retries with backoff on 429/5xx. A failed tool goes back to the planner as an error message instead of crashing the run. |
| **Loop limits** | `max_tool_rounds` (4) per planning attempt, `max_budget_revisions` (3), `max_followups` (2), and LangGraph's `recursion_limit` (50) as a hard stop. |
| **Caching** | Redis (or in-memory) cache for places (24h), hotels (6h), forecasts (3h), last year's weather (30d) and exchange rates (6h). Failures are never cached. |

**Recursion limit maths:** one planning attempt is at most 4 × (planner + tools) + 1 final
planner + extract_costs + budget_check = 11 steps. Adding extract and start_planning, plus 3
revisions of 11 steps each, plus finalize, gives 47, so the limit is 50.

### Data sources

| Data | Source | Key |
|---|---|---|
| Weather on the travel dates | Open-Meteo forecast (≤15 days), or the same dates last year for later trips | none |
| Geocoding | OpenStreetMap Nominatim (handles regions like "Goa"), with Open-Meteo as fallback | none |
| Attractions, restaurants, activities | Google Places API (New), with Tavily as fallback | `GPLACES_API_KEY` (optional) |
| Hotels | Google Places for names and ratings, plus Tavily web search for current nightly prices | `TAVILY_API_KEY` |
| Transport | Tavily web search | `TAVILY_API_KEY` |
| Exchange rates | ExchangeRate-API (free open endpoint if no key) | optional |

Hotel prices come from web search, not a booking API, so they're estimates and the plan says so.

## Running it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env            # add GROQ_API_KEY and TAVILY_API_KEY at minimum

# optional: persistent memory + shared cache
docker compose up -d            # then set DATABASE_URL and REDIS_URL in .env

uvicorn main:app --reload       # API on :8000
streamlit run streamlit_app.py  # UI on :8501
```

### API

| Endpoint | |
|---|---|
| `POST /chat` | `{"message": "...", "thread_id": "optional"}` → reply, trip details, stats |
| `POST /chat/stream` | Same input. Streams NDJSON events: `status`, `token`, `revising`, `final`, `error` |
| `GET /trips/{thread_id}` | Current trip details for a conversation |
| `GET /health` | Status and cache hit rate |

Requests are rate-limited per IP (`RATE_LIMIT`, default 20/minute).

## Testing and evaluation

```bash
pytest                                    # offline: fake LLMs, no keys needed
python -m evals.run_evals                 # 30 single-turn trips + 5 multi-turn conversations, real APIs
python -m evals.run_evals --revisions 0 --tag baseline   # same run with the budget loop off
```

The evaluation reports completion rate, extraction accuracy, **budget adherence** (overall and for
deliberately tight budgets), how many plans needed revising, conversation pass rate,
average LLM/tool calls and tokens per plan, p50/p95 latency and cache hit rate. Results are saved
to `evals/results/`.

Set `LANGSMITH_TRACING=true` to trace every node, tool call and token in LangSmith.

## Project structure

```
agent/
  state.py              TripState, TripDetails and CostBreakdown schemas
  nodes.py              graph nodes and routing logic
  agentic_workflow.py   GraphBuilder and checkpointer setup
prompt_library/prompt.py
tools/                  LangChain tools (thin wrappers over utils/)
utils/                  weather, places, hotels, FX, calculator, cache, HTTP, model loader
main.py                 FastAPI backend
streamlit_app.py        chat UI
evals/                  evaluation dataset and runner
tests/                  unit, graph and API tests
config/config.yaml      models, loop limits, cache TTLs
```
