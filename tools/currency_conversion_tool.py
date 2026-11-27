from langchain_core.tools import tool

from utils.currency_converter import CurrencyConverter


def make_currency_tools(fx: CurrencyConverter) -> list:
    @tool
    def convert_currency(amount: float, from_currency: str, to_currency: str) -> float:
        """Convert an amount between currencies using current exchange rates (ISO codes, e.g. USD, INR)."""
        return fx.convert(amount, from_currency, to_currency)

    return [convert_currency]
