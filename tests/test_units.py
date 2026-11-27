from datetime import date

import pytest

from agent.nodes import detail_changes, missing_fields, normalise_details, budget_summary
from agent.state import TripDetails, merge_stats
from utils.cache import MemoryCache, cached_call
from utils.expense_calculator import Calculator
from utils.text import strip_think, trim
from utils.weather_info import same_day_last_year, split_dates, trip_dates

TODAY = date(2026, 11, 27)


# ---- calculator ---------------------------------------------------------------

def test_calculator():
    assert Calculator.hotel_cost(2500, 4, 2) == 20000
    assert Calculator.group_cost(1200, 4) == 4800
    assert Calculator.total([1, 2.5, 3]) == 6.5
    assert Calculator.daily_budget(1000, 4) == 250
    assert Calculator.daily_budget(1000, 0) == 0
    with pytest.raises(ValueError):
        Calculator.hotel_cost(-1, 2)


# ---- extraction validation ----------------------------------------------------

def test_normalise_rejects_implausible_values():
    out = normalise_details(
        TripDetails(destination="Goa", start_date="2020-01-01", num_days=0, budget=-5,
                    currency="rupees", num_travellers=500),
        TODAY,
    )
    assert out["destination"] == "Goa"
    assert out["start_date"] is None  # in the past
    assert out["num_days"] is None and out["budget"] is None
    assert out["currency"] is None and out["num_travellers"] is None


def test_normalise_accepts_valid_values():
    out = normalise_details(
        TripDetails(start_date="2026-12-20", num_days=5, budget=50000, currency="inr",
                    num_travellers=4, special_requests=["veg food", "Veg food", " beaches "]),
        TODAY,
    )
    assert out["start_date"] == "2026-12-20" and out["currency"] == "INR"
    assert out["special_requests"] == ["veg food", "beaches"]


def test_detail_changes_ignores_equivalent_values():
    state = {"destination": "Goa", "budget": 50000.0, "currency": "INR"}
    assert detail_changes(state, {"destination": "Goa, India", "budget": 50000.2, "currency": "inr"}) == {}
    assert detail_changes(state, {"destination": "Manali"}) == {"destination": "Manali"}
    assert detail_changes(state, {"budget": None}) == {}


def test_missing_fields_respects_assumptions():
    state = {"destination": "Goa", "num_days": 3, "start_date": "2026-12-20", "num_travellers": 2,
             "assumptions": {"budget": "No budget given"}}
    assert missing_fields(state) == []
    assert missing_fields({"destination": "Goa"}) == ["start_date", "num_days", "budget", "num_travellers"]


# ---- state reducers -------------------------------------------------------------

def test_merge_stats_sums_and_resets():
    s = merge_stats({}, {"reset": True, "llm_calls": 1})
    s = merge_stats(s, {"llm_calls": 1, "tool_calls": 3})
    assert s == {"llm_calls": 2, "tool_calls": 3}
    assert merge_stats(s, {"reset": True, "llm_calls": 1}) == {"llm_calls": 1}


# ---- budget summary -------------------------------------------------------------

def test_budget_summary_numbers_are_computed():
    text = budget_summary({
        "currency": "INR", "total_cost": 45000, "budget": 50000, "budget_status": "within",
        "num_days": 5, "num_travellers": 4, "revision_count": 1,
        "cost_breakdown": {"accommodation": 30000, "food": 15000, "activities": 0},
    })
    assert "45,000 INR" in text and "5,000 INR to spare" in text
    assert "Per person: 11,250 INR" in text and "revised 1 time" in text
    assert "Activities" not in text  # zero rows are hidden


# ---- cache ------------------------------------------------------------------------

def test_cached_call_hits_and_does_not_cache_failures():
    cache = MemoryCache()
    calls = []

    def fetch():
        calls.append(1)
        return "result"

    assert cached_call(cache, "ns", 60, fetch, "Goa") == "result"
    assert cached_call(cache, "ns", 60, fetch, "  goa ") == "result"  # normalised key
    assert len(calls) == 1 and cache.stats["hit_rate"] == 0.5

    def boom():
        raise RuntimeError("down")

    with pytest.raises(RuntimeError):
        cached_call(cache, "ns2", 60, boom, "x")
    assert cache.get("ns2") is None


def test_memory_cache_expiry():
    cache = MemoryCache()
    cache.set("k", "v", ttl=-1)
    assert cache.get("k") is None


# ---- weather date logic -------------------------------------------------------------

def test_split_dates_forecast_vs_typical():
    near = split_dates(trip_dates(date(2026, 12, 1), 3), TODAY)
    assert len(near[0]) == 3 and near[1] == []
    far = split_dates(trip_dates(date(2027, 3, 1), 2), TODAY)
    assert far[0] == [] and len(far[1]) == 2
    edge = split_dates(trip_dates(date(2026, 12, 11), 4), TODAY)  # horizon is 12 Dec
    assert [d.day for d in edge[0]] == [11, 12] and [d.day for d in edge[1]] == [13, 14]


def test_same_day_last_year_leap_day():
    assert same_day_last_year(date(2028, 2, 29)) == date(2027, 2, 28)


# ---- text -------------------------------------------------------------------------------

def test_strip_think_and_trim():
    assert strip_think("<think>hmm</think>\nHello") == "Hello"
    assert strip_think("Hi <think>never closed") == "Hi"
    assert trim("abcdef", 3) == "abc …[truncated]"


# ---- geocoding fallback --------------------------------------------------------------

class _Resp:
    def __init__(self, data, status=200):
        self._data, self.status_code = data, status

    def json(self):
        return self._data

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(self.status_code)


class _FakeHttp:
    def get(self, url, **kwargs):
        if "nominatim" in url:
            return _Resp({}, status=503)  # force the fallback path
        return _Resp({"results": [
            {"name": "Genoa", "country": "Italy", "latitude": 44.4, "longitude": 8.9, "population": 580000},
            {"name": "Goa", "country": "Philippines", "latitude": 13.7, "longitude": 123.5, "population": 20000},
            {"name": "Goa", "country": "India", "latitude": 15.3, "longitude": 74.1, "population": None},
        ]})


def test_geocode_fallback_filters_by_country_and_exact_name():
    from utils.weather_info import WeatherService

    svc = WeatherService(_FakeHttp(), MemoryCache(), {})
    assert svc.geocode("Goa", "India")["country"] == "India"
    assert svc.geocode("Goa")["name"] == "Goa"  # exact match beats the bigger 'Genoa'
