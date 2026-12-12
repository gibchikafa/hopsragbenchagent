"""The planner: the sample's host agent, which hands each request to the Airbnb or the weather agent.

The sample's routing agent is an ADK agent that reads the Agent Cards of two
remote agents at start-up, lists them in its prompt, and has one tool,
`send_message(agent_name, task)`, written against the A2A client by hand,
with the task and context ids of each agent kept in session state.

Here it is a Claude Agent SDK run, and each remote agent is a tool of its own:
`remote_agent("airbnb").as_tool("claude_agents")`. There is no URL and no
credential in this file. A name is looked up in the project's agent directory
and the agent is called over A2A with this deployment's own key. What Claude
is told a tool does is taken from the agent's card, read on the first turn, as
the sample's roster was.

What the sample kept in session state, the SDK keeps:

- A question a remote agent asks (the Airbnb agent, when dates are missing)
  pauses this agent's turn, so you answer it in the chat with the planner.
- When you answer, the turn runs again from the start and Claude calls the
  tool again; the call follows the task it already opened rather than starting
  a second one.
- Each remote agent's turn is a child of this one in the trace.

The sample's Gradio page is the Hopsworks chat panel: tool calls show as
progress chips instead of printed function calls.
"""

from __future__ import annotations

import os
from typing import Any

from claude_agent_sdk import create_sdk_mcp_server
from hopsworks_agents.protocol import AgentApp, AgentError, remote_agent

import claude_run


#: The deployment names of the agents to hand requests to, in this project.
AGENTS = [
    name.strip()
    for name in os.environ.get("AIRBNB_PLANNER_AGENTS", "airbnb,weather").split(",")
    if name.strip()
]
#: The in-process MCP server the tools live on; the SDK names them `mcp__agents__ask_<name>`.
SERVER = "agents"

SYSTEM_PROMPT = """You are an expert routing delegator. You hand a traveller's questions about
weather or accommodation to the specialized remote agents your tools reach, and bring back
what they say.

- Delegate with the tools: one tool per remote agent. Rely on them strictly; do not answer
  from your own knowledge or assumptions. If nothing a tool does fits the request, say what
  you can help with.
- A remote agent sees nothing of this conversation but the request you give it. Put in
  everything relevant to that agent, such as the place, dates and guests said earlier, and
  nothing else.
- Never ask the traveller for permission before calling an agent. When a request needs
  several agents, call each of them.
- Always present the complete and detailed response of the remote agent, links included.
- Do not ask a remote agent to confirm information or actions.
- If a tool says the person is being asked something, end your reply there: do not call the
  tool again and do not answer for them. If it says the agent gave no answer, say that the
  agent is not available just now.
- Focus on the most recent parts of the conversation.
"""

app = AgentApp(
    name="Airbnb Planner",
    description="Plans a stay: hands weather questions to the weather agent and "
    "accommodation searches to the Airbnb agent, over A2A.",
    framework="claude_agents",
    welcome_message="Hello! I can check the weather and find Airbnb accommodation.",
    suggested_prompts=[
        "Tell me about weather in LA, CA",
        "Please find a room in LA, CA, June 20-25, 2027, two adults",
        "Find me a place to stay in Seattle, WA and tell me what the weather is like there",
    ],
    tool_events=True,
)

_tools: list[Any] = []


def _said_by(card: Any) -> str:
    """What an agent's card says it does, for Claude to choose by.

    A card is the remote agent's own account of itself, and goes into a prompt:
    with agents outside the project, show the model only cards you trust.
    """
    skills = "; ".join(
        f"{skill.name}: {skill.description}"
        + (f" (e.g. {skill.examples[0]})" if skill.examples else "")
        for skill in card.skills
    )
    said = f"Ask the {card.name}. {card.description}"
    if skills:
        said += f" Skills: {skills}."
    return said[:900] + " Give the whole request in words."


async def _remote_tools() -> list[Any]:
    """One tool per remote agent, described by its card; made on the first turn and kept."""
    if not _tools:
        made = []
        for name in AGENTS:
            agent = remote_agent(name)
            try:
                description = _said_by(await agent.card())
            except AgentError:
                # not deployed or not running just now: the next turn looks again
                continue
            made.append(agent.as_tool("claude_agents", name=f"ask_{name}", description=description))
        if len(made) < len(AGENTS):
            return made
        _tools.extend(made)
    return _tools


def _chip(tool: str, args: dict[str, Any]) -> tuple[str, str]:
    """A call to a remote agent as a progress chip: `airbnb agent`, with what it was asked."""
    return tool.rsplit("__ask_", 1)[-1] + " agent", str(args.get("request", ""))


@app.stream
async def stream(request, ctx):
    """Claude's text streams to the traveller, and each call to a remote agent shows as a chip."""
    if not request.text:
        raise AgentError("The message is empty.", code="invalid_request", status_code=400)
    tools = await _remote_tools()
    if not tools:
        raise AgentError(
            f"None of the agents {', '.join(AGENTS)} could be reached. "
            "Deploy and start them in this project first.",
            code="upstream_error",
            status_code=503,
        )
    opts = claude_run.options(
        SYSTEM_PROMPT,
        mcp_servers={SERVER: create_sdk_mcp_server(name=SERVER, version="1.0.0", tools=tools)},
        allowed_tools=[f"mcp__{SERVER}__{tool.name}" for tool in tools],
    )
    said = False
    async for text in claude_run.run(
        ctx, claude_run.with_history(ctx, request), opts, "planner", _chip
    ):
        said = True
        yield text
    if not said:
        yield "Sorry, I could not put a reply together just then. Could you say that again?"
    # A question of a remote agent pauses the turn here, when the stream ends:
    # nothing to do for it in this handler.


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8080)
