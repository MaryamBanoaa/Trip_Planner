"""Exceptions raised by the trip planner."""


class TripPlannerError(Exception):
    """Base class for errors raised by this project."""


class ConfigError(TripPlannerError):
    """Missing or invalid configuration, such as an API key."""


class ToolUnavailableError(TripPlannerError):
    """An external data source can't be used: not configured, or it failed."""
