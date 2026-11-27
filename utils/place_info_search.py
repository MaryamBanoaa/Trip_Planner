"""Place search: Google Places (New) first, falling back to Tavily web search.

Results are reduced to the fields the planner needs (name, rating, price level,
address) before going back to the LLM. That keeps the token count down.
"""

from __future__ import annotations

import os

from exception import ToolUnavailableError
from logger import get_logger
from utils.cache import BaseCache, cached_call
from utils.http import HttpClient
from utils.text import trim

log = get_logger(__name__)

PLACES_URL = "https://places.googleapis.com/v1/places:searchText"
# The field mask lowers both the response size and the per-request price tier.
PLACES_FIELDS = (
    "places.displayName,places.formattedAddress,places.rating,"
    "places.userRatingCount,places.priceLevel"
)
PRICE_LEVELS = {
    "PRICE_LEVEL_FREE": "free",
    "PRICE_LEVEL_INEXPENSIVE": "inexpensive",
    "PRICE_LEVEL_MODERATE": "moderate",
    "PRICE_LEVEL_EXPENSIVE": "expensive",
    "PRICE_LEVEL_VERY_EXPENSIVE": "very expensive",
}


class GooglePlacesClient:
    def __init__(self, http: HttpClient, api_key: str | None = None):
        self.http = http
        self.api_key = api_key or os.getenv("GPLACES_API_KEY")

    def search(self, query: str, limit: int = 8) -> list[dict]:
        if not self.api_key:
            raise ToolUnavailableError("GPLACES_API_KEY is not set")
        resp = self.http.post(
            PLACES_URL,
            json={"textQuery": query, "pageSize": limit},
            headers={"X-Goog-Api-Key": self.api_key, "X-Goog-FieldMask": PLACES_FIELDS},
        )
        if resp.status_code != 200:
            raise ToolUnavailableError(f"Google Places returned HTTP {resp.status_code}")
        return [
            {
                "name": (p.get("displayName") or {}).get("text"),
                "rating": p.get("rating"),
                "reviews": p.get("userRatingCount"),
                "price": PRICE_LEVELS.get(p.get("priceLevel", "")),
                "address": p.get("formattedAddress"),
            }
            for p in resp.json().get("places", [])
        ]


def format_places(places: list[dict]) -> str:
    lines = []
    for p in places:
        bits = [p["name"] or "Unnamed"]
        if p.get("rating"):
            bits.append(f"{p['rating']}★ ({p.get('reviews') or 0} reviews)")
        if p.get("price"):
            bits.append(p["price"])
        if p.get("address"):
            bits.append(p["address"])
        lines.append("- " + " | ".join(bits))
    return "\n".join(lines)


class WebSearch:
    """Thin wrapper around Tavily, created on first use."""

    def __init__(self, max_results: int = 5):
        self.max_results = max_results
        self._tool = None

    def _client(self):
        if self._tool is None:
            if not os.getenv("TAVILY_API_KEY"):
                raise ToolUnavailableError("TAVILY_API_KEY is not set")
            from langchain_tavily import TavilySearch

            self._tool = TavilySearch(
                max_results=self.max_results, topic="general", include_answer="advanced"
            )
        return self._tool

    def search(self, query: str) -> str:
        result = self._client().invoke({"query": query})
        if isinstance(result, str):
            return result
        if not isinstance(result, dict) or result.get("error"):
            raise ToolUnavailableError(f"Web search failed: {result.get('error') if isinstance(result, dict) else result}")
        parts = []
        if result.get("answer"):
            parts.append(f"Summary: {result['answer']}")
        for r in (result.get("results") or [])[:3]:
            snippet = " ".join((r.get("content") or "").split())[:300]
            parts.append(f"- {r.get('title')}: {snippet} ({r.get('url')})")
        if not parts:
            raise ToolUnavailableError("Web search returned no results")
        return "\n".join(parts)


class PlaceSearch:
    def __init__(self, places: GooglePlacesClient, web: WebSearch, cache: BaseCache, ttl: int, max_chars: int):
        self.places = places
        self.web = web
        self.cache = cache
        self.ttl = ttl
        self.max_chars = max_chars

    def _search(self, kind: str, place: str, places_query: str | None, web_query: str) -> str:
        def fetch() -> str:
            if places_query:
                try:
                    results = self.places.search(places_query)
                    if results:
                        return f"Source: Google Places\n{format_places(results)}"
                except Exception as exc:
                    log.warning("Google Places failed for %r (%s); falling back to web search", places_query, exc)
            return f"Source: web search\n{self.web.search(web_query)}"

        return trim(cached_call(self.cache, f"places:{kind}", self.ttl, fetch, place, places_query, web_query), self.max_chars)

    def attractions(self, place: str) -> str:
        return self._search(
            "attractions", place,
            f"top tourist attractions in {place}",
            f"top attractions and must-see places in and around {place}, including off-beat spots",
        )

    def restaurants(self, place: str, preference: str = "") -> str:
        pref = f"{preference} " if preference else ""
        return self._search(
            "restaurants", place,
            f"best {pref}restaurants in {place}",
            f"best {pref}restaurants in {place} with average price for two",
        )

    def activities(self, place: str) -> str:
        return self._search(
            "activities", place,
            f"things to do and activities in {place}",
            f"popular activities and experiences in {place} with prices",
        )

    def transportation(self, place: str) -> str:
        # Places returns places, not transport options, so this goes straight to the web.
        return self._search(
            "transport", place, None,
            f"how to get around {place}: local transport options and typical fares",
        )
