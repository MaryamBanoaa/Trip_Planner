"""Deterministic trip-cost arithmetic. The LLM never does sums itself."""

from collections.abc import Iterable


class Calculator:
    @staticmethod
    def hotel_cost(price_per_night: float, nights: int, rooms: int = 1) -> float:
        if price_per_night < 0 or nights < 0 or rooms < 1:
            raise ValueError("price and nights must be >= 0 and rooms >= 1")
        return round(price_per_night * nights * rooms, 2)

    @staticmethod
    def group_cost(cost_per_person: float, num_travellers: int) -> float:
        if cost_per_person < 0 or num_travellers < 1:
            raise ValueError("cost must be >= 0 and travellers >= 1")
        return round(cost_per_person * num_travellers, 2)

    @staticmethod
    def total(costs: Iterable[float]) -> float:
        return round(sum(float(c) for c in costs), 2)

    @staticmethod
    def daily_budget(total: float, days: int) -> float:
        return round(total / days, 2) if days > 0 else 0.0
