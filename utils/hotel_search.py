"""Hotel options with current nightly prices.

Hotel names and ratings come from Google Places, and prices come from a live
web search for the travel month. There's no booking API here; a provider such as
a booking or hotel-rates API can be added behind ``HotelSearch.search`` later.
"""

from __future__ import annotations

from datetime import date

from logger import get_logger
from utils.cache import BaseCache, cached_call
from utils.place_info_search import GooglePlacesClient, WebSearch, format_places
from utils.text import trim

log = get_logger(__name__)


class HotelSearch:
    def __init__(self, places: GooglePlacesClient, web: WebSearch, cache: BaseCache, ttl: int, max_chars: int):
        self.places = places
        self.web = web
        self.cache = cache
        self.ttl = ttl
        self.max_chars = max_chars

    def search(self, place: str, check_in: date, nights: int, max_price_per_night: float | None, currency: str) -> str:
        month = check_in.strftime("%B %Y")
        tier = f"under {max_price_per_night:,.0f} {currency} per night " if max_price_per_night else ""

        def fetch() -> str:
            sections = []
            try:
                found = self.places.search(f"{'budget ' if max_price_per_night else ''}hotels in {place}")
                if found:
                    sections.append("Hotels (Google Places):\n" + format_places(found))
            except Exception as exc:
                log.warning("Google Places hotel search failed (%s)", exc)
            prices = self.web.search(f"hotels in {place} {tier}price per night in {currency} {month}")
            sections.append(f"Current prices (web search, {month}):\n{prices}")
            sections.append("Prices come from web search; verify them on a booking site.")
            return "\n\n".join(sections)

        return trim(
            cached_call(self.cache, "hotels", self.ttl, fetch, place, month, max_price_per_night, currency),
            self.max_chars,
        )
