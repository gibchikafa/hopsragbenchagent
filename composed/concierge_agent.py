"""The agent that calls another: a shop concierge that has the pricing agent quote orders.

A Claude Agent SDK agent whose one tool is another Hopsworks agent.
`remote_agent("pricing")` names an agent deployment of the same project, and
`as_tool("claude_agents")` puts it on the concierge's in-process MCP server
as `quote_order`. There is no URL and no credential in this file: the SDK
finds the deployment in the project's agent directory and calls it over A2A
with this deployment's own key. To use an agent somewhere else, give its URL
and the headers it wants: `remote_agent("https://...", headers={...})`.

What the SDK does around the tool call, which this example lets you see:

- The pricing agent asks a person before a bulk discount. Its question pauses
  this agent's turn, so you answer it in the chat with the concierge. The tool
  tells Claude the person is being asked, and the turn pauses when the run
  ends.
- When you answer, the turn runs again from the start, and Claude calls the
  tool again, likely in other words. The call is the same one by its place in
  the turn, so it follows the task it already opened: the order is quoted
  once, and the pricing agent's task list shows one task.
- The pricing agent's turn is a child of this one in the trace.

Every built-in Claude Code tool is switched off: a concierge talks to customers,
it does not edit files.

The runtime is the Claude Code CLI bundled with `claude-agent-sdk`. It signs in
with `ANTHROPIC_API_KEY`, or with the Claude Code login the deployment form
connects (`CLAUDE_CODE_OAUTH_TOKEN`).
"""

from __future__ import annotations

import os
from typing import Any

from claude_agent_sdk import (
    AssistantMessage,
    ClaudeAgentOptions,
    ResultMessage,
    StreamEvent,
    TextBlock,
    ToolResultBlock,
    ToolUseBlock,
    UserMessage,
    create_sdk_mcp_server,
    query,
)
from hopsworks_agents.protocol import AgentApp, AgentError, remote_agent


#: The deployment name of `pricing_agent.py` in this project.
PRICING_AGENT = "pricing"
#: An alias the bundled Claude Code resolves, rather than a model id it may predate.
MODEL = os.environ.get("COMPOSED_CLAUDE_MODEL", "sonnet")
#: The in-process MCP server the tool lives on; the SDK names it `mcp__shop__quote_order`.
SERVER = "shop"

SYSTEM_PROMPT = """You are the concierge of a furniture shop. Be brief and friendly.

When a customer wants a price, call quote_order with the whole order in words: the items
and how many of each. Another agent prices it, and sees nothing of this conversation but
what you give it. Pass its quote on with the amounts exactly as it gave them; never work out
or change a price yourself.

If the tool says the person is being asked something, end your reply there: do not call the
tool again and do not answer for them. If it says the agent gave no answer, apologise and
say the quote is not available just now.
"""

app = AgentApp(
    name="Concierge",
    description="Takes a furniture order and has the pricing agent quote it.",
    framework="claude_agents",
    welcome_message="Hello! Tell me what you would like to order and I will get you a price.",
    suggested_prompts=["I would like 3 lamps and 2 desks", "How much for eight chairs?"],
    tool_events=True,
)

pricing = remote_agent(PRICING_AGENT)
#: The pricing agent as a tool for Claude. The description is what Claude decides by.
quote_order = pricing.as_tool(
    "claude_agents",
    name="quote_order",
    description="Get a price for a furniture order from the pricing agent. "
    "Give the items and quantities in words, like '3 lamps and 2 desks'.",
)


def _prompt(ctx, request) -> str:
    """This turn's message, after the turns before it: every run is a new session for the SDK."""
    lines = []
    for turn in ctx.history:
        content = str(turn.get("content") or "").strip()
        if content:
            lines.append(f"{'user' if turn.get('role') == 'user' else 'assistant'}: {content}")
    if not lines:
        return request.text
    return "Conversation so far:\n" + "\n".join(lines) + f"\n\nuser: {request.text}"


def _text_of(blocks: Any) -> str:
    if isinstance(blocks, str):
        return blocks
    return "".join(block.text for block in blocks or () if isinstance(block, TextBlock))


@app.stream
async def stream(request, ctx):
    """Claude's text streams to the customer, and the call to the pricing agent shows as a progress chip."""
    if not request.text:
        raise AgentError("The message is empty.", code="invalid_request", status_code=400)
    options = ClaudeAgentOptions(
        system_prompt=SYSTEM_PROMPT,
        model=MODEL,
        # no Bash, Read or Edit, and nothing from the pod's own Claude settings
        tools=[],
        setting_sources=[],
        mcp_servers={
            SERVER: create_sdk_mcp_server(name=SERVER, version="1.0.0", tools=[quote_order])
        },
        allowed_tools=[f"mcp__{SERVER}__{quote_order.name}"],
        strict_mcp_config=True,
        max_turns=4,
        include_partial_messages=True,
    )
    streamed = False
    final = failure = ""
    try:
        async for message in query(prompt=_prompt(ctx, request), options=options):
            if isinstance(message, StreamEvent):
                event = message.event or {}
                delta = event.get("delta") or {}
                if event.get("type") == "content_block_delta" and delta.get("type") == "text_delta":
                    text = delta.get("text") or ""
                    if text:
                        streamed = True
                        yield text
            elif isinstance(message, AssistantMessage):
                if getattr(message, "error", None):
                    # Claude Code's own account of why the run is failing
                    failure = _text_of(message.content).strip() or str(message.error)
                for block in message.content:
                    if isinstance(block, ToolUseBlock):
                        await ctx.emit_event(
                            "pricing agent",
                            status="running",
                            message=str((block.input or {}).get("request", ""))[:200],
                            event_id=block.id,
                        )
            elif isinstance(message, UserMessage) and isinstance(message.content, list):
                for block in message.content:
                    if isinstance(block, ToolResultBlock):
                        await ctx.emit_event(
                            "pricing agent", status="done", event_id=block.tool_use_id
                        )
            elif isinstance(message, ResultMessage) and not message.is_error:
                final = str(message.result or "").strip()
    except Exception as err:
        raise AgentError(
            f"Claude Code could not run the concierge: {failure or err}",
            code="upstream_error",
            status_code=502,
        ) from err
    if not streamed:
        yield final or "Sorry, I could not put a reply together just then. Could you say that again?"
    # A question of the pricing agent pauses the turn here, when the stream ends:
    # nothing to do for it in this handler.


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8080)
