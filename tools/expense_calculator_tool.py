from langchain_core.tools import tool

from utils.expense_calculator import Calculator


def make_calculator_tools() -> list:
    @tool
    def estimate_hotel_cost(price_per_night: float, nights: int, rooms: int = 1) -> float:
        """Total accommodation cost: price per room per night x nights x rooms."""
        return Calculator.hotel_cost(price_per_night, nights, rooms)

    @tool
    def calculate_group_cost(cost_per_person: float, num_travellers: int) -> float:
        """Cost for the whole group from a per-person cost (e.g. entry tickets, meals)."""
        return Calculator.group_cost(cost_per_person, num_travellers)

    @tool
    def calculate_total_expense(costs: list[float]) -> float:
        """Add up a list of costs, e.g. [accommodation, food, activities, transport]."""
        return Calculator.total(costs)

    @tool
    def calculate_daily_budget(total_cost: float, days: int) -> float:
        """Average spend per day: total cost divided by the number of days."""
        return Calculator.daily_budget(total_cost, days)

    return [estimate_hotel_cost, calculate_group_cost, calculate_total_expense, calculate_daily_budget]
