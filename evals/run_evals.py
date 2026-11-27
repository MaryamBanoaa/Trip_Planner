"""Run the trip planner against a fixed set of trips and report metrics.

Uses the real LLMs and APIs, so it needs your .env keys. It runs one case at a
time by default to stay within free-tier rate limits.

Examples:
    python -m evals.run_evals --limit 5                       # quick smoke run
    python -m evals.run_evals                                 # all single-turn + conversation cases
    python -m evals.run_evals --revisions 0 --tag baseline    # budget loop off, for comparison
    python -m evals.run_evals --only conversations

Results are written to evals/results/<tag>-<timestamp>.json, with a summary table printed.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import time
import uuid
from datetime import date, datetime, timedelta
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

from langchain_core.messages import HumanMessage  # noqa: E402

from agent.agentic_workflow import GraphBuilder  # noqa: E402
from agent.nodes import missing_fields  # noqa: E402

ROOT = Path(__file__).resolve().parent
SYMBOLS = {"INR": "₹", "USD": "$", "EUR": "€", "GBP": "£"}


def fill_dates(text: str, today: date) -> str:
    """Replace {date+N} with the ISO date N days from today."""
    while "{date+" in text:
        start = text.index("{date+")
        end = text.index("}", start)
        days = int(text[start + 6 : end])
        text = text[:start] + (today + timedelta(days=days)).isoformat() + text[end + 1 :]
    return text


def single_turn_prompt(case: dict, phrasings: list[str], index: int, today: date) -> str:
    symbol = SYMBOLS.get(case["currency"], "")
    budget_text = f"{symbol}{case['budget']:,}" if symbol else f"{case['budget']:,} {case['currency']}"
    return phrasings[index % len(phrasings)].format(
        days=case["days"], destination=case["destination"], travellers=case["travellers"],
        date=(today + timedelta(days=case["start_in_days"])).isoformat(), budget_text=budget_text,
    )


async def run_turn(graph, builder, thread: str, text: str) -> tuple[dict, float, str | None]:
    started = time.perf_counter()
    try:
        values = await graph.ainvoke({"messages": [HumanMessage(text)]}, builder.run_config(thread))
        return values, time.perf_counter() - started, None
    except Exception as exc:
        return {}, time.perf_counter() - started, f"{type(exc).__name__}: {exc}"[:300]


def classify(before: dict, after: dict) -> str:
    if not after.get("itinerary"):
        return "question"
    if before.get("itinerary") == after.get("itinerary"):
        return "answer"
    return "plan"


async def eval_single(graph, builder, case: dict, phrasings: list[str], i: int, today: date) -> dict:
    prompt = single_turn_prompt(case, phrasings, i, today)
    values, latency, error = await run_turn(graph, builder, str(uuid.uuid4()), prompt)
    stats = values.get("run_stats") or {}
    total, budget = values.get("total_cost"), values.get("budget")
    return {
        "id": case["id"], "kind": "single", "prompt": prompt, "tight": bool(case.get("tight")), "error": error,
        "completed": bool(values.get("itinerary")),
        "asked_followup": bool(values) and not values.get("itinerary"),
        "extracted_ok": all([
            values.get("num_days") == case["days"],
            values.get("num_travellers") == case["travellers"],
            budget is not None and abs(budget - case["budget"]) < 1,
        ]),
        "budget": budget, "total_cost": total,
        "budget_status": values.get("budget_status"),
        "within_budget": (total is not None and budget is not None and total <= budget),
        "revisions": values.get("revision_count", 0),
        "latency_s": round(latency, 2), **{k: stats.get(k, 0) for k in ("llm_calls", "tool_calls", "input_tokens", "output_tokens")},
    }


async def eval_conversation(graph, builder, conv: dict, today: date) -> dict:
    thread, before, outcomes, errors, latency = str(uuid.uuid4()), {}, [], [], 0.0
    check_failures = []
    for n, turn in enumerate(conv["turns"], start=1):
        values, took, error = await run_turn(graph, builder, thread, fill_dates(turn, today))
        latency += took
        if error:
            errors.append(error)
            break
        outcomes.append(classify(before, values))
        known = conv.get("checks", {}).get(f"after_turn_{n}_known")
        if known:
            still_missing = set(known) & set(missing_fields(values))
            if still_missing:
                check_failures.append(f"turn {n}: still asking for {sorted(still_missing)}")
        before = values
    for field, expected in (conv.get("checks", {}).get("final") or {}).items():
        actual = before.get(field)
        ok = abs(actual - expected) < 1 if isinstance(expected, (int, float)) and actual is not None else actual == expected
        if not ok:
            check_failures.append(f"final {field}: expected {expected}, got {actual}")
    passed = not errors and outcomes == conv["expect"] and not check_failures
    return {
        "id": conv["id"], "kind": "conversation", "passed": passed, "expected": conv["expect"], "got": outcomes,
        "check_failures": check_failures, "error": errors[0] if errors else None, "latency_s": round(latency, 2),
    }


def pct(part: int, whole: int) -> str:
    return f"{part / whole:.0%} ({part}/{whole})" if whole else "n/a"


def summarise(results: list[dict], cache_stats: dict | None) -> dict:
    single = [r for r in results if r["kind"] == "single"]
    convs = [r for r in results if r["kind"] == "conversation"]
    done = [r for r in single if r["completed"]]
    priced = [r for r in done if r["total_cost"] is not None and r["budget"] is not None]
    lat = [r["latency_s"] for r in done]
    summary = {
        "single_turn_cases": len(single),
        "completion_rate": pct(len(done), len(single)),
        "no_unneeded_followups": pct(sum(not r["asked_followup"] for r in single), len(single)),
        "extraction_accuracy": pct(sum(r["extracted_ok"] for r in single), len(single)),
        "budget_adherence": pct(sum(r["within_budget"] for r in priced), len(priced)),
        "budget_adherence_tight": pct(sum(r["within_budget"] for r in priced if r["tight"]), sum(r["tight"] for r in priced)),
        "plans_needing_revision": pct(sum(r["revisions"] > 0 for r in done), len(done)),
        "fixed_on_first_revision": pct(
            sum(r["revisions"] == 1 and r["within_budget"] for r in done), sum(r["revisions"] > 0 for r in done)
        ),
        "errors": sum(bool(r.get("error")) for r in results),
        "conversation_pass_rate": pct(sum(r["passed"] for r in convs), len(convs)),
    }
    if done:
        summary.update({
            "avg_llm_calls": round(statistics.mean(r["llm_calls"] for r in done), 1),
            "avg_tool_calls": round(statistics.mean(r["tool_calls"] for r in done), 1),
            "avg_tokens": round(statistics.mean(r["input_tokens"] + r["output_tokens"] for r in done)),
            "latency_p50_s": round(statistics.median(lat), 1),
            "latency_p95_s": round(sorted(lat)[max(0, int(len(lat) * 0.95) - 1)], 1),
        })
    if cache_stats:
        summary["cache_hit_rate"] = cache_stats.get("hit_rate")
    return summary


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--limit", type=int, help="Only run the first N single-turn cases")
    parser.add_argument("--only", choices=["single", "conversations"], help="Run one group only")
    parser.add_argument("--revisions", type=int, help="Override max_budget_revisions (0 turns the loop off)")
    parser.add_argument("--tag", default="run", help="Name for the results file")
    parser.add_argument("--pause", type=float, default=2.0, help="Seconds between cases, for rate limits")
    args = parser.parse_args()

    data = json.loads((ROOT / "trips.json").read_text())
    builder = GraphBuilder()
    if args.revisions is not None:
        builder.settings.max_budget_revisions = args.revisions
    graph = builder.build()
    today = date.today()

    results = []
    if args.only != "conversations":
        cases = data["single_turn"][: args.limit] if args.limit else data["single_turn"]
        for i, case in enumerate(cases):
            r = await eval_single(graph, builder, case, data["phrasings"], i, today)
            results.append(r)
            mark = "ERR" if r["error"] else ("✓" if r["within_budget"] else "✗")
            print(f"[{i + 1}/{len(cases)}] {mark} {case['id']}: total={r['total_cost']} budget={r['budget']} "
                  f"revisions={r['revisions']} {r['latency_s']}s {r['error'] or ''}")
            await asyncio.sleep(args.pause)
    if args.only != "single":
        for conv in data["conversations"]:
            r = await eval_conversation(graph, builder, conv, today)
            results.append(r)
            print(f"[conv] {'✓' if r['passed'] else '✗'} {conv['id']}: expected {r['expected']} got {r['got']} "
                  f"{r['check_failures'] or ''} {r['error'] or ''}")
            await asyncio.sleep(args.pause)

    cache_stats = builder.services.cache.stats if builder.services else None
    summary = summarise(results, cache_stats)
    out_dir = ROOT / "results"
    out_dir.mkdir(exist_ok=True)
    out = out_dir / f"{args.tag}-{datetime.now():%Y%m%d-%H%M%S}.json"
    out.write_text(json.dumps({
        "summary": summary,
        "settings": {"max_budget_revisions": builder.settings.max_budget_revisions, "config_llm": builder.config.get("llm")},
        "results": results,
    }, indent=2, default=str))

    print("\n| Metric | Value |\n|---|---|")
    for key, value in summary.items():
        print(f"| {key.replace('_', ' ')} | {value} |")
    print(f"\nSaved {out.relative_to(ROOT.parent)}")


if __name__ == "__main__":
    asyncio.run(main())
