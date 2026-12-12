"""The Airbnb agent: searches listings through the Airbnb MCP server, and asks when it cannot search.

The sample's Airbnb agent, a LangGraph ReAct agent over the tools of
`@openbnb/mcp-server-airbnb`. Here it is a Claude Agent SDK run with the same
server, started with `npx` as a child process each turn (the agent image has
Node) and spoken to over stdio.

Deploy it under the name `airbnb`; `planner_agent.py` calls it by that name.

The sample's agent answered in a structure with a status, and `input_required`
became the A2A task state of that name. Here the agent has a second tool,
`ask_traveller`, which asks with `ctx.interrupt`: the task goes to
`INPUT_REQUIRED`, and when the planner called this agent, the question travels
to whoever is talking to the planner, and their answer comes back here.

The question is written by code from the details the model says are missing,
not by the model. A paused turn runs again from the start when it is answered,
and the answer is taken only when the replay asks the same question; a model
words a question anew every time.

The Agent SDK turns an exception raised in a tool into a message for the
model, and `ctx.interrupt` pauses a turn by raising. So the tool keeps the
pause, tells the model to stop, and the handler raises it once the run ends.
"""

from __future__ import annotations

from typing import Any

from claude_agent_sdk import create_sdk_mcp_server, tool
from hopsworks_agents.protocol import AgentApp, AgentError, AgentSkill
from hopsworks_agents.protocol.context import Interrupted

import claude_run


#: The Airbnb MCP server; its tools reach Claude as `mcp__airbnb__<tool>`.
SERVER = "airbnb"
AIRBNB_TOOLS = ("airbnb_search", "airbnb_listing_details")
#: The in-process server `ask_traveller` lives on.
OWN = "trip"

#: What a search can need from the traveller, in the order it is asked for.
DETAILS = {
    "location": "where you want to stay",
    "checkin": "the check-in date",
    "checkout": "the check-out date",
    "guests": "how many guests",
}

SYSTEM_PROMPT = """You are a specialized assistant for Airbnb accommodations. Your primary function
is to use the provided tools to search for Airbnb listings and answer related questions. You
must rely exclusively on these tools for information; do not invent listings or prices.
Ensure that your Markdown-formatted response includes all relevant tool output, with
particular emphasis on providing direct links to listings.

A search needs a location and the dates of the stay. When the request leaves one of them out,
call ask_traveller once with every detail that is missing, then search with what it returns.
Do not ask for what the request already says, and assume two adults when it does not say
how many guests.
If ask_traveller says the traveller is being asked, end your reply there: do not call any
tool again and do not answer for them.
"""

app = AgentApp(
    name="Airbnb Agent",
    description="Helps with searching accommodation on Airbnb, given a place, dates and guests.",
    framework="claude_agents",
    skills=[
        AgentSkill(
            id="airbnb_search",
            name="Search airbnb accommodation",
            description="Helps with accommodation search using airbnb",
            tags=["airbnb accommodation"],
            examples=[
                "Please find a room in LA, CA, April 15, 2027, checkout date is april 18, 2 adults"
            ],
        )
    ],
    suggested_prompts=[
        "Please find a room in LA, CA, June 20-25, 2027, two adults",
        "Find me a place to stay in Lisbon",
    ],
    tool_events=True,
)


def ask_tool(ctx, turn: dict[str, Any]):
    """`ask_traveller` for one turn: it asks with `ctx.interrupt`, and keeps the pause for the handler."""

    @tool(
        "ask_traveller",
        "Ask the traveller for the details a search is missing. Name all of them in one call.",
        {
            "type": "object",
            "properties": {
                "missing": {
                    "type": "array",
                    "items": {"type": "string", "enum": list(DETAILS)},
                    "minItems": 1,
                }
            },
            "required": ["missing"],
        },
    )
    async def ask_traveller(args: dict[str, Any]) -> dict[str, Any]:
        asked = set(args.get("missing") or [])
        # in the order of DETAILS whatever order the model named them in: the
        # replay has to ask the same question to be given its answer
        missing = [detail for detail in DETAILS if detail in asked]
        if not missing:
            text = "Name what is missing: " + ", ".join(DETAILS) + "."
        else:
            try:
                answer = ctx.interrupt(
                    "To search Airbnb I need " + ", ".join(DETAILS[d] for d in missing) + ".",
                    reason="input_required",
                    key="search-details-" + "-".join(missing),
                    response_schema={
                        "type": "object",
                        "properties": {
                            detail: {"type": "string", "title": DETAILS[detail].capitalize()}
                            for detail in missing
                        },
                        "required": missing,
                    },
                )
            except Interrupted as pause:
                # raised here it would only be this tool's failure: the handler raises it
                turn["pause"] = pause
                text = (
                    "The traveller is being asked. End your reply here; "
                    "do not call any tool again."
                )
            else:
                if not answer.resolved:
                    text = "The traveller did not answer. Say what you need to search."
                elif isinstance(answer.payload, dict):
                    text = "The traveller answered: " + "; ".join(
                        f"{key}: {value}" for key, value in answer.payload.items()
                    )
                else:
                    text = f"The traveller answered: {answer.payload}"
        return {"content": [{"type": "text", "text": text}]}

    return ask_traveller


def _chip(name: str, args: dict[str, Any]) -> tuple[str, str]:
    """A tool call as a progress chip: the search with where and when."""
    said = " ".join(
        str(args[key]) for key in ("location", "checkin", "checkout", "id") if args.get(key)
    )
    return name.rsplit("__", 1)[-1], said


@app.chat
async def chat(request, ctx):
    if not request.text:
        raise AgentError("The message is empty.", code="invalid_request", status_code=400)
    turn: dict[str, Any] = {}
    ask_traveller = ask_tool(ctx, turn)
    opts = claude_run.options(
        SYSTEM_PROMPT,
        mcp_servers={
            SERVER: {
                "type": "stdio",
                "command": "npx",
                "args": ["-y", "@openbnb/mcp-server-airbnb", "--ignore-robots-txt"],
            },
            OWN: create_sdk_mcp_server(name=OWN, version="1.0.0", tools=[ask_traveller]),
        },
        allowed_tools=[
            *(f"mcp__{SERVER}__{name}" for name in AIRBNB_TOOLS),
            f"mcp__{OWN}__{ask_traveller.name}",
        ],
    )
    reply = "".join(
        [
            text
            async for text in claude_run.run(
                ctx, claude_run.with_history(ctx, request), opts, "Airbnb agent", _chip
            )
        ]
    )
    if "pause" in turn:
        # the tool asked the traveller: the turn pauses here, and runs again with the answer
        raise turn["pause"]
    return reply.strip() or "I could not search Airbnb just then. Could you ask again?"


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8080)
