"""Currency conversion with cached daily rates.

Uses ExchangeRate-API with a key when EXCHANGE_RATE_API_KEY is set, otherwise its
free open-access endpoint.
"""

from __future__ import annotations

import os

from exception import ToolUnavailableError
from utils.cache import BaseCache, cached_call
from utils.http import HttpClient

KEYED_URL = "https://v6.exchangerate-api.com/v6/{key}/latest/{base}"
OPEN_URL = "https://open.er-api.com/v6/latest/{base}"


class CurrencyConverter:
    def __init__(self, http: HttpClient, cache: BaseCache, ttl: int, api_key: str | None = None):
        self.http = http
        self.cache = cache
        self.ttl = ttl
        self.api_key = api_key or os.getenv("EXCHANGE_RATE_API_KEY")

    def rates(self, base: str) -> dict[str, float]:
        base = base.upper()

        def fetch():
            if self.api_key:
                resp = self.http.get(KEYED_URL.format(key=self.api_key, base=base))
                field = "conversion_rates"
            else:
                resp = self.http.get(OPEN_URL.format(base=base))
                field = "rates"
            if resp.status_code != 200:
                raise ToolUnavailableError(f"Exchange-rate API returned HTTP {resp.status_code}")
            data = resp.json()
            if data.get("result") not in (None, "success") or field not in data:
                raise ToolUnavailableError(f"Exchange-rate API error: {data.get('error-type', 'unknown')}")
            return data[field]

        return cached_call(self.cache, "fx_rates", self.ttl, fetch, base)

    def convert(self, amount: float, from_currency: str, to_currency: str) -> float:
        to_currency = to_currency.upper()
        if from_currency.upper() == to_currency:
            return round(amount, 2)
        rates = self.rates(from_currency)
        if to_currency not in rates:
            raise ValueError(f"Unknown currency code: {to_currency}")
        return round(amount * rates[to_currency], 2)
