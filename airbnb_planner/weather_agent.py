"""The weather agent: US forecasts and alerts, from an MCP server it starts itself.

The sample's weather agent, an ADK `LlmAgent` with an `MCPToolset` over stdio.
Here it is a Claude Agent SDK run whose only tools are the three of
`weather_mcp.py`, which the SDK starts as a child process each turn and speaks
MCP to, as the ADK toolset did.

Deploy it under the name `weather`; `planner_agent.py` calls it by that name.
What the sample wrote by hand around the agent is the SDK's here: the Agent
Card comes from `AgentApp` (name, description and the skill below), the A2A
routes and the task store with it, and the address in the card is the
deployment's own.
"""

from __future__ import annotations

import sys
from pathlib import Path

from hopsworks_agents.protocol import AgentApp, AgentError, AgentSkill

import claude_run


#: The MCP server's name; its tools reach Claude as `mcp__weather__<tool>`.
SERVER = "weather"
TOOLS = ("get_alerts", "get_forecast", "get_forecast_by_city")

SYSTEM_PROMPT = """You are a specialized weather forecast assistant. Your primary function is to
use the provided tools to retrieve and relay weather information in response to user queries.
You must rely exclusively on these tools for data and refrain from inventing information.
The tools cover the United States only: say so when asked about a place elsewhere.
Ensure that all responses include the detailed output from the tools used and are formatted
in Markdown.
"""

app = AgentApp(
    name="Weather Agent",
    description="Helps with weather: forecasts for a US city and active alerts for a US state.",
    framework="claude_agents",
    skills=[
        AgentSkill(
            id="weather_search",
            name="Search weather",
            description="Helps with weather in city, or states",
            tags=["weather"],
            examples=["weather in LA, CA"],
        )
    ],
    suggested_prompts=["Tell me about weather in LA, CA", "Any weather alerts in TX?"],
    tool_events=True,
)


@app.stream
async def stream(request, ctx):
    if not request.text:
        raise AgentError("The message is empty.", code="invalid_request", status_code=400)
    opts = claude_run.options(
        SYSTEM_PROMPT,
        mcp_servers={
            SERVER: {
                "type": "stdio",
                "command": sys.executable,
                "args": [str(Path(__file__).with_name("weather_mcp.py"))],
            }
        },
        allowed_tools=[f"mcp__{SERVER}__{tool}" for tool in TOOLS],
        max_turns=6,
    )
    said = False
    async for text in claude_run.run(
        ctx, claude_run.with_history(ctx, request), opts, "weather agent"
    ):
        said = True
        yield text
    if not said:
        yield "I could not get the weather just then. Could you ask again?"


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8080)
