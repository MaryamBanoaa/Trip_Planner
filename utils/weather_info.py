"""Weather for the actual travel dates, from Open-Meteo (free, no API key).

- Dates within the forecast horizon (about 15 days) use the real forecast.
- Dates further out use the same dates last year as a "typical weather" guide,
  because no forecast exists that far ahead.
"""

from __future__ import annotations

import threading
import time
from datetime import date, timedelta

from exception import ToolUnavailableError
from logger import get_logger
from utils.cache import BaseCache, cached_call
from utils.http import HttpClient

log = get_logger(__name__)

NOMINATIM_URL = "https://nominatim.openstreetmap.org/search"
USER_AGENT = "ai-trip-planner/0.2 (open-source demo app)"
_NOMINATIM_LOCK = threading.Lock()
_NOMINATIM_LAST = [0.0]
GEOCODE_URL = "https://geocoding-api.open-meteo.com/v1/search"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
FORECAST_HORIZON_DAYS = 15

WMO_CODES = {
    0: "clear sky", 1: "mainly clear", 2: "partly cloudy", 3: "overcast",
    45: "fog", 48: "fog", 51: "light drizzle", 53: "drizzle", 55: "heavy drizzle",
    56: "freezing drizzle", 57: "freezing drizzle", 61: "light rain", 63: "rain",
    65: "heavy rain", 66: "freezing rain", 67: "freezing rain", 71: "light snow",
    73: "snow", 75: "heavy snow", 77: "snow grains", 80: "rain showers",
    81: "rain showers", 82: "violent rain showers", 85: "snow showers",
    86: "snow showers", 95: "thunderstorm", 96: "thunderstorm with hail",
    99: "thunderstorm with hail",
}


def trip_dates(start: date, num_days: int) -> list[date]:
    return [start + timedelta(days=i) for i in range(num_days)]


def split_dates(dates: list[date], today: date) -> tuple[list[date], list[date]]:
    """Split trip dates into (forecastable, beyond the forecast horizon)."""
    horizon = today + timedelta(days=FORECAST_HORIZON_DAYS)
    forecast = [d for d in dates if today <= d <= horizon]
    typical = [d for d in dates if d > horizon or d < today]
    return forecast, typical


def same_day_last_year(d: date) -> date:
    try:
        return d.replace(year=d.year - 1)
    except ValueError:  # 29 Feb
        return d.replace(year=d.year - 1, day=28)


class WeatherService:
    def __init__(self, http: HttpClient, cache: BaseCache, ttl: dict):
        self.http = http
        self.cache = cache
        self.ttl = ttl

    def geocode(self, city: str, country: str = "") -> dict:
        """Resolve a destination to coordinates.

        Nominatim (OpenStreetMap) handles regions and tourist areas such as "Goa" or
        "Coorg". Open-Meteo's geocoder only knows towns (it maps "Goa" to Genoa), so
        it's only the fallback, filtered by country.
        """

        def fetch():
            try:
                return self._nominatim(city, country)
            except Exception as exc:
                log.warning("Nominatim failed for %r (%s); trying Open-Meteo geocoder", city, exc)
            return self._open_meteo_geocode(city, country)

        loc = cached_call(self.cache, "geocode", self.ttl.get("geocode", 2592000), fetch, city, country)
        if not loc:
            raise ToolUnavailableError(f"Couldn't find a location called '{city}'. Try adding the country.")
        return loc

    def _nominatim(self, city: str, country: str) -> dict | None:
        # Usage policy: identify the app, at most 1 request/second, cache results.
        with _NOMINATIM_LOCK:
            wait = 1.0 - (time.monotonic() - _NOMINATIM_LAST[0])
            if wait > 0:
                time.sleep(wait)
            resp = self.http.get(
                NOMINATIM_URL,
                params={"q": f"{city}, {country}" if country else city, "format": "jsonv2", "limit": 1},
                headers={"User-Agent": USER_AGENT},
            )
            _NOMINATIM_LAST[0] = time.monotonic()
        resp.raise_for_status()
        results = resp.json()
        if not results:
            return None
        r = results[0]
        return {
            "name": r.get("name") or city,
            "country": r.get("display_name", "").split(",")[-1].strip(),
            "latitude": float(r["lat"]),
            "longitude": float(r["lon"]),
        }

    def _open_meteo_geocode(self, city: str, country: str) -> dict | None:
        resp = self.http.get(GEOCODE_URL, params={"name": city, "count": 10, "format": "json"})
        resp.raise_for_status()
        results = resp.json().get("results") or []
        if country:
            results = [r for r in results if (r.get("country") or "").casefold() == country.casefold()]
        exact = [r for r in results if (r.get("name") or "").casefold() == city.casefold()]
        candidates = sorted(exact or results, key=lambda r: r.get("population") or 0, reverse=True)
        if not candidates:
            return None
        r = candidates[0]
        return {"name": r.get("name"), "country": r.get("country"), "latitude": r["latitude"], "longitude": r["longitude"]}

    def _daily(self, url: str, loc: dict, start: date, end: date, ttl: int, namespace: str) -> dict:
        def fetch():
            resp = self.http.get(
                url,
                params={
                    "latitude": loc["latitude"],
                    "longitude": loc["longitude"],
                    "start_date": start.isoformat(),
                    "end_date": end.isoformat(),
                    "daily": "weather_code,temperature_2m_max,temperature_2m_min,precipitation_sum",
                    "timezone": "auto",
                },
            )
            resp.raise_for_status()
            daily = resp.json().get("daily") or {}
            # Store as {iso_date: [code, tmax, tmin, rain_mm]}.
            return {
                day: [code, tmax, tmin, rain]
                for day, code, tmax, tmin, rain in zip(
                    daily.get("time", []),
                    daily.get("weather_code", []),
                    daily.get("temperature_2m_max", []),
                    daily.get("temperature_2m_min", []),
                    daily.get("precipitation_sum", []),
                )
            }

        return cached_call(self.cache, namespace, ttl, fetch, loc["latitude"], loc["longitude"], start, end) or {}

    def trip_weather(self, city: str, start: date, num_days: int, country: str = "", today: date | None = None) -> str:
        today = today or date.today()
        loc = self.geocode(city, country)
        forecast_dates, typical_dates = split_dates(trip_dates(start, num_days), today)
        lines = [f"Weather for {loc['name']}, {loc.get('country') or ''}".strip(", ")]

        if forecast_dates:
            data = self._daily(
                FORECAST_URL, loc, forecast_dates[0], forecast_dates[-1],
                self.ttl.get("weather_forecast", 10800), "weather_forecast",
            )
            for d in forecast_dates:
                lines.append(_format_day(d, data.get(d.isoformat()), "forecast"))

        if typical_dates:
            past = [same_day_last_year(d) for d in typical_dates]
            data = self._daily(
                ARCHIVE_URL, loc, past[0], past[-1],
                self.ttl.get("weather_typical", 2592000), "weather_typical",
            )
            for d, p in zip(typical_dates, past):
                lines.append(_format_day(d, data.get(p.isoformat()), "typical: same date last year"))
            lines.append(
                "Dates beyond the 15-day forecast window show last year's weather as a guide."
            )
        return "\n".join(lines)


def _format_day(d: date, row: list | None, source: str) -> str:
    if not row or row[1] is None:
        return f"{d.isoformat()}: no data ({source})"
    code, tmax, tmin, rain = row
    desc = WMO_CODES.get(int(code), "mixed") if code is not None else "mixed"
    rain_txt = f", {rain:.0f} mm rain" if rain else ""
    return f"{d.isoformat()}: {tmax:.0f}°C / {tmin:.0f}°C, {desc}{rain_txt} ({source})"
