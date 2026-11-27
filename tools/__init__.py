from tools.currency_conversion_tool import make_currency_tools
from tools.expense_calculator_tool import make_calculator_tools
from tools.hotel_search_tool import make_hotel_tools
from tools.place_search_tool import make_place_tools
from tools.weather_info_tool import make_weather_tools
from utils.services import Services


def build_tools(services: Services) -> list:
    return [
        *make_weather_tools(services.weather),
        *make_hotel_tools(services.hotels),
        *make_place_tools(services.places),
        *make_calculator_tools(),
        *make_currency_tools(services.fx),
    ]
