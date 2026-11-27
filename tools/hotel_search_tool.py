from datetime import date

from langchain_core.tools import tool

from utils.hotel_search import HotelSearch


def make_hotel_tools(hotels: HotelSearch) -> list:
    @tool
    def search_hotels(
        place: str,
        check_in: str,
        nights: int,
        currency: str,
        max_price_per_night: float | None = None,
    ) -> str:
        """Find hotels with current price-per-night estimates for the travel dates.

        Args:
            place: Destination, e.g. "Goa".
            check_in: Check-in date, YYYY-MM-DD.
            nights: Number of nights.
            currency: Currency to quote prices in, e.g. "INR".
            max_price_per_night: Optional upper limit per room per night, for budget trips.
        """
        return hotels.search(place, date.fromisoformat(check_in), nights, max_price_per_night, currency.upper())

    return [search_hotels]
