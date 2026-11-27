from langchain_core.tools import tool

from utils.place_info_search import PlaceSearch


def make_place_tools(places: PlaceSearch) -> list:
    @tool
    def search_attractions(place: str) -> str:
        """Find top attractions and sights in and around a place, including off-beat spots."""
        return places.attractions(place)

    @tool
    def search_restaurants(place: str, preference: str = "") -> str:
        """Find well-rated restaurants in a place.

        Args:
            place: Destination, e.g. "Goa".
            preference: Optional food preference, e.g. "vegetarian", "seafood", "budget".
        """
        return places.restaurants(place, preference)

    @tool
    def search_activities(place: str) -> str:
        """Find popular activities and experiences in a place, with prices where available."""
        return places.activities(place)

    @tool
    def search_transportation(place: str) -> str:
        """Find how to get around a place: local transport options and typical fares."""
        return places.transportation(place)

    return [search_attractions, search_restaurants, search_activities, search_transportation]
