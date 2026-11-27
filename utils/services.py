"""Builds the shared clients (HTTP, cache, data services) once, from config."""

from __future__ import annotations

import os
from dataclasses import dataclass

from utils.cache import BaseCache, build_cache
from utils.currency_converter import CurrencyConverter
from utils.hotel_search import HotelSearch
from utils.http import HttpClient
from utils.place_info_search import GooglePlacesClient, PlaceSearch, WebSearch
from utils.weather_info import WeatherService


@dataclass
class Services:
    cache: BaseCache
    weather: WeatherService
    places: PlaceSearch
    hotels: HotelSearch
    fx: CurrencyConverter
    max_result_chars: int


def build_services(config: dict, cache: BaseCache | None = None) -> Services:
    tools_cfg = config.get("tools", {})
    ttl = config.get("cache", {}).get("ttl_seconds", {})
    max_chars = int(tools_cfg.get("max_result_chars", 1500))

    cache = cache or build_cache(os.getenv("REDIS_URL"))
    http = HttpClient(
        timeout=float(tools_cfg.get("http_timeout_seconds", 10)),
        retries=int(tools_cfg.get("http_retries", 3)),
    )
    google = GooglePlacesClient(http)
    web = WebSearch()
    return Services(
        cache=cache,
        weather=WeatherService(http, cache, ttl),
        places=PlaceSearch(google, web, cache, int(ttl.get("places", 86400)), max_chars),
        hotels=HotelSearch(google, web, cache, int(ttl.get("hotels", 21600)), max_chars),
        fx=CurrencyConverter(http, cache, int(ttl.get("fx_rates", 21600))),
        max_result_chars=max_chars,
    )
