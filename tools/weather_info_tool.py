from datetime import date

from langchain_core.tools import tool

from utils.weather_info import WeatherService


def make_weather_tools(weather: WeatherService) -> list:
    @tool
    def get_weather_for_trip(city: str, country: str, start_date: str, num_days: int) -> str:
        """Get the day-by-day weather for a trip.

        Args:
            city: Destination city or region, e.g. "Goa".
            country: Country of the destination, e.g. "India". Needed to avoid look-alike places.
            start_date: First day of the trip, YYYY-MM-DD.
            num_days: Number of days in the trip.
        """
        return weather.trip_weather(city, date.fromisoformat(start_date), max(1, min(num_days, 30)), country)

    return [get_weather_for_trip]
