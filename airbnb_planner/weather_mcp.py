"""The weather MCP server: US forecasts and alerts from the National Weather Service.

The sample's `weather_mcp.py`, run the same way: `weather_agent.py` starts it
as a child process and speaks MCP to it over stdio. Its three tools are the
sample's. One thing changed: a city is turned into coordinates by asking
Nominatim directly over HTTP rather than through `geopy`, which the agent image
does not carry, so the example needs no requirements file.

Neither service wants a key. Both want a User-Agent that says who is calling.
"""

from __future__ import annotations

from typing import Any

import httpx
from mcp.server.fastmcp import FastMCP


mcp = FastMCP("weather")

NWS_URL = "https://api.weather.gov"
GEOCODE_URL = "https://nominatim.openstreetmap.org/search"
USER_AGENT = "hopsworks-agent-examples-weather"
REQUEST_TIMEOUT = 20.0
GEOCODE_TIMEOUT = 10.0

http_client = httpx.AsyncClient(
    headers={"User-Agent": USER_AGENT, "Accept": "application/geo+json"},
    timeout=REQUEST_TIMEOUT,
    follow_redirects=True,
)


async def _get(url: str) -> dict[str, Any] | None:
    """The JSON a National Weather Service address answers with, or None when it does not."""
    try:
        response = await http_client.get(url)
        response.raise_for_status()
        return response.json()
    except (httpx.HTTPError, ValueError):
        return None


def _alert(feature: dict[str, Any]) -> str:
    props = feature.get("properties", {})
    return (
        f"Event: {props.get('event', 'Unknown Event')}\n"
        f"Area: {props.get('areaDesc', 'N/A')}\n"
        f"Severity: {props.get('severity', 'N/A')}\n"
        f"Certainty: {props.get('certainty', 'N/A')}\n"
        f"Urgency: {props.get('urgency', 'N/A')}\n"
        f"Effective: {props.get('effective', 'N/A')}\n"
        f"Expires: {props.get('expires', 'N/A')}\n"
        f"Description: {(props.get('description') or 'No description provided.').strip()}\n"
        f"Instructions: {(props.get('instruction') or 'No instructions provided.').strip()}"
    )


def _period(period: dict[str, Any]) -> str:
    return (
        f"{period.get('name', 'Unknown Period')}:\n"
        f"  Temperature: {period.get('temperature', 'N/A')}°{period.get('temperatureUnit', 'F')}\n"
        f"  Wind: {period.get('windSpeed', 'N/A')} {period.get('windDirection', 'N/A')}\n"
        f"  Short Forecast: {period.get('shortForecast', 'N/A')}\n"
        f"  Detailed Forecast: "
        f"{(period.get('detailedForecast') or 'No detailed forecast provided.').strip()}"
    )


@mcp.tool()
async def get_alerts(state: str) -> str:
    """Get active weather alerts for a specific US state.

    Args:
        state: The two-letter US state code (e.g., CA, NY, TX). Case-insensitive.
    """
    if not isinstance(state, str) or len(state) != 2 or not state.isalpha():
        return "Invalid input. Please provide a two-letter US state code (e.g., CA)."
    code = state.upper()
    data = await _get(f"{NWS_URL}/alerts/active/area/{code}")
    if data is None:
        return f"Failed to retrieve weather alerts for {code}."
    features = data.get("features")
    if not features:
        return f"No active weather alerts found for {code}."
    return "\n---\n".join(_alert(feature) for feature in features)


@mcp.tool()
async def get_forecast(latitude: float, longitude: float) -> str:
    """Get the weather forecast for a specific location using latitude and longitude.

    Args:
        latitude: The latitude of the location (e.g., 34.05).
        longitude: The longitude of the location (e.g., -118.25).
    """
    if not (-90 <= latitude <= 90 and -180 <= longitude <= 180):
        return (
            "Invalid latitude or longitude provided. Latitude must be between -90 and 90, "
            "Longitude between -180 and 180."
        )
    # the service wants at most four decimal places
    points = await _get(f"{NWS_URL}/points/{latitude:.4f},{longitude:.4f}")
    if points is None or "properties" not in points:
        return f"Unable to retrieve NWS gridpoint information for {latitude:.4f},{longitude:.4f}."
    forecast_url = points["properties"].get("forecast")
    if not forecast_url:
        return f"Could not find the NWS forecast endpoint for {latitude:.4f},{longitude:.4f}."
    forecast = await _get(forecast_url)
    if forecast is None or "properties" not in forecast:
        return "Failed to retrieve detailed forecast data from NWS."
    periods = forecast["properties"].get("periods")
    if not periods:
        return "No forecast periods found for this location from NWS."
    return "\n---\n".join(_period(period) for period in periods[:5])


@mcp.tool()
async def get_forecast_by_city(city: str, state: str) -> str:
    """Get the weather forecast for a specific US city and state by first finding its coordinates.

    Args:
        city: The name of the city (e.g., "Los Angeles", "New York").
        state: The two-letter US state code (e.g., CA, NY). Case-insensitive.
    """
    if not city or not isinstance(city, str):
        return "Invalid city name provided."
    if not state or not isinstance(state, str) or len(state) != 2 or not state.isalpha():
        return "Invalid state code. Please provide the two-letter US state abbreviation (e.g., CA)."
    place = f"{city.strip()}, {state.strip().upper()}"
    try:
        response = await http_client.get(
            GEOCODE_URL,
            params={"q": f"{place}, USA", "format": "json", "limit": 1},
            headers={"Accept": "application/json"},
            timeout=GEOCODE_TIMEOUT,
        )
        response.raise_for_status()
        found = response.json()
    except httpx.TimeoutException:
        return f"Could not get coordinates for '{place}': The location service timed out."
    except (httpx.HTTPError, ValueError):
        return f"Could not get coordinates for '{place}': The location service returned an error."
    if not found:
        return (
            f"Could not find coordinates for '{place}'. "
            "Please check the spelling or try a nearby city."
        )
    return await get_forecast(float(found[0]["lat"]), float(found[0]["lon"]))


if __name__ == "__main__":
    mcp.run(transport="stdio")
