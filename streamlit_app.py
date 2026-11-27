"""Streamlit chat front end. Run the FastAPI backend first (see README)."""

import json
import os
import uuid

import requests
import streamlit as st

API_URL = os.getenv("TRIP_PLANNER_API_URL", "http://localhost:8000")
FIELD_NAMES = {
    "destination": "Destination",
    "start_date": "Start date",
    "num_days": "Days",
    "num_travellers": "Travellers",
    "budget": "Budget",
}

st.set_page_config(page_title="AI Trip Planner", page_icon="🌍", layout="wide")


def new_trip() -> None:
    st.session_state.thread_id = str(uuid.uuid4())
    st.session_state.history = []
    st.session_state.trip = {}
    st.session_state.stats = {}


if "thread_id" not in st.session_state:
    new_trip()

# ---- sidebar: the slots the agent has filled so far ------------------------------
with st.sidebar:
    st.header("Trip details")
    trip = st.session_state.trip
    for field, label in FIELD_NAMES.items():
        value = trip.get(field)
        if field == "budget" and value:
            value = f"{value:,.0f} {trip.get('currency') or ''}"
        if value:
            assumed = " *(assumed)*" if field in (trip.get("assumptions") or {}) else ""
            st.markdown(f"**{label}:** {value}{assumed}")
        elif field in (trip.get("assumptions") or {}):
            st.markdown(f"**{label}:** *not given*")
        else:
            st.markdown(f"**{label}:** —")
    if trip.get("special_requests"):
        st.markdown("**Preferences:** " + ", ".join(trip["special_requests"]))

    if trip.get("total_cost"):
        st.divider()
        status = {"within": "✅ Within budget", "over": "⚠️ Over budget"}.get(trip.get("budget_status"), "")
        st.metric("Estimated total", f"{trip['total_cost']:,.0f} {trip.get('currency') or ''}", help=status or None)
        if status:
            st.caption(status + (f" · revised {trip['revision_count']}×" if trip.get("revision_count") else ""))

    if trip.get("has_itinerary") and st.session_state.history:
        plan = next((m["content"] for m in reversed(st.session_state.history) if m["role"] == "assistant"), "")
        st.download_button("Download plan (.md)", plan, file_name="trip_plan.md", mime="text/markdown")

    st.divider()
    if st.button("Start a new trip", use_container_width=True):
        new_trip()
        st.rerun()
    if st.session_state.stats:
        s = st.session_state.stats
        st.caption(
            f"Last turn: {s.get('llm_calls', 0)} LLM calls · {s.get('tool_calls', 0)} tool calls · "
            f"{s.get('input_tokens', 0) + s.get('output_tokens', 0):,} tokens · {s.get('latency_s', 0)}s"
        )

# ---- chat --------------------------------------------------------------------------
st.title("🌍 AI Trip Planner")
st.caption("Tell me where you'd like to go. I'll ask for anything else I need, then build a plan that fits your budget.")

for msg in st.session_state.history:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

prompt = st.chat_input("e.g. Plan a 5-day trip to Goa for 4 people in December")
if prompt:
    st.session_state.history.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        status = st.status("Thinking…", expanded=False)
        draft = st.empty()
        draft_text, reply = "", None
        try:
            with requests.post(
                f"{API_URL}/chat/stream",
                json={"message": prompt, "thread_id": st.session_state.thread_id},
                stream=True,
                timeout=(5, 300),
            ) as resp:
                if resp.status_code == 429:
                    st.warning("You're sending messages too quickly. Please wait a minute and try again.")
                resp.raise_for_status()
                for line in resp.iter_lines(decode_unicode=True):
                    if not line:
                        continue
                    ev = json.loads(line)
                    kind = ev.get("type")
                    if kind == "token":
                        draft_text += ev["text"]
                        draft.markdown(draft_text + " ▌")
                    elif kind in ("status", "revising"):
                        status.update(label=ev["text"])
                        status.write(ev["text"])
                        if kind == "revising" or ev.get("tools"):
                            # Text before a tool call is just thinking aloud; a revision starts a new draft.
                            draft_text = ""
                            draft.empty()
                    elif kind == "final":
                        reply = ev["reply"]
                        st.session_state.trip = ev["trip"]
                        st.session_state.stats = ev.get("stats", {})
                    elif kind == "error":
                        st.error(ev["message"])
        except requests.RequestException:
            if not reply:
                st.error(f"Couldn't reach the planner API at {API_URL}. Is the backend running?")

        if reply:
            status.update(label="Done", state="complete")
            draft.markdown(reply)
            st.session_state.history.append({"role": "assistant", "content": reply})
            st.rerun()  # refresh the sidebar with the updated trip details
        else:
            status.update(label="Failed", state="error")
