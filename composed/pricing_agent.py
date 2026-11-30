"""The agent that is called: quotes a furniture order, and asks before a bulk discount.

A Claude Agent SDK agent. Claude reads the order in whatever words it comes
("three lamps and a couple of desks") and calls one tool, `quote_order`, with
the items; the prices, the total and the discount rule are code, so a quote
is never a number the model made up. Every built-in Claude Code tool is
switched off: this agent prices orders, it does not edit files.

Deploy it under the name `pricing`; `concierge_agent.py` calls it by that name.

A quote above `APPROVAL_ABOVE` gets a bulk discount, which a person has to
approve first. The tool asks with `ctx.interrupt`. Called by the concierge
through `remote_agent`, the question travels to whoever is talking to the
concierge, and their answer comes back here.

The Agent SDK turns an exception raised in a tool into a message for the
model, and `ctx.interrupt` pauses a turn by raising. So the tool keeps the
pause, tells the model to stop, and the handler raises it once the run ends.
When the person answers, the turn runs again from the start, Claude calls the
tool again, and this time `ctx.interrupt` returns the answer.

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
    TextBlock,
    create_sdk_mcp_server,
    query,
    tool,
)
from hopsworks_agents.protocol import AgentApp, AgentError
from hopsworks_agents.protocol.context import Interrupted


PRICES = {"lamp": 40.0, "desk": 320.0, "chair": 150.0, "shelf": 90.0}
#: A quote above this gets the bulk discount, once a person approved it.
APPROVAL_ABOVE = 1000.0
BULK_DISCOUNT = 0.1
#: An alias the bundled Claude Code resolves, rather than a model id it may predate.
MODEL = os.environ.get("COMPOSED_CLAUDE_MODEL", "sonnet")
#: The in-process MCP server the tool lives on; the SDK names it `mcp__pricing__quote_order`.
SERVER = "pricing"

SYSTEM_PROMPT = f"""You price furniture orders for a shop.

The shop sells: {", ".join(f"{item} ({price:.0f} EUR)" for item, price in PRICES.items())}.

Work out which items the customer wants and how many of each, then call quote_order once
with all of them. Reply with the quote the tool returns, in one or two plain sentences,
keeping its amounts exactly. Never work out a price yourself.

If the order names nothing the shop sells, say what the shop sells and ask what they would like.
If the tool says a person is being asked something, end your reply there: do not call the tool
again and do not answer for them.
"""

app = AgentApp(
    name="Pricing",
    description="Quotes a price for an order of furniture, given the items and quantities.",
    framework="claude_agents",
    suggested_prompts=["3 lamps and 2 desks", "eight chairs, please"],
)


def quote(order: dict[str, int], ctx) -> str:
    """The quote for an order, asking a person first when it earns the bulk discount.

    Raises:
        Interrupted: The discount is waiting for a person's approval.
    """
    total = sum(PRICES[item] * quantity for item, quantity in order.items())
    lines = ", ".join(f"{quantity} {item}" for item, quantity in sorted(order.items()))
    if total <= APPROVAL_ABOVE:
        return f"{lines}: {total:.2f} EUR."
    discounted = total * (1 - BULK_DISCOUNT)
    # The key names the action and its amount: the answer is for this discount
    # on this order, and for no other.
    answer = ctx.interrupt(
        f"Apply the 10% bulk discount to {lines}? {total:.2f} EUR becomes {discounted:.2f} EUR.",
        key=f"bulk-discount-{lines}-{discounted:.2f}",
        response_schema={
            "type": "object",
            "properties": {"approved": {"type": "boolean"}},
            "required": ["approved"],
        },
    )
    approved = answer.resolved and (
        answer.payload.get("approved")
        if isinstance(answer.payload, dict)
        else str(answer.payload).strip().lower() in ("yes", "y", "true", "approved")
    )
    if approved:
        return f"{lines}: {discounted:.2f} EUR, with the 10% bulk discount."
    return f"{lines}: {total:.2f} EUR, without the bulk discount."


def quote_tool(ctx, turn: dict[str, Any]):
    """`quote_order` for one turn: it prices with `quote`, and keeps a pause for the handler."""

    @tool(
        "quote_order",
        "Price an order. Give every item the customer wants with its quantity.",
        {
            "type": "object",
            "properties": {
                "items": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "item": {"type": "string", "enum": sorted(PRICES)},
                            "quantity": {"type": "integer", "minimum": 1},
                        },
                        "required": ["item", "quantity"],
                    },
                }
            },
            "required": ["items"],
        },
    )
    async def quote_order(args: dict[str, Any]) -> dict[str, Any]:
        order: dict[str, int] = {}
        for entry in args.get("items") or []:
            item = str(entry.get("item", "")).lower().rstrip("s")
            if item in PRICES:
                order[item] = order.get(item, 0) + int(entry.get("quantity") or 0)
        if not order:
            text = "Nothing in that order is something the shop sells."
        else:
            try:
                text = quote(order, ctx)
            except Interrupted as pause:
                # raised here it would only be this tool's failure: the handler raises it
                turn["pause"] = pause
                text = (
                    "A person is being asked to approve the bulk discount. "
                    "End your reply here; do not call this tool again."
                )
        return {"content": [{"type": "text", "text": text}]}

    return quote_order


def _text_of(blocks: Any) -> str:
    if isinstance(blocks, str):
        return blocks
    return "".join(block.text for block in blocks or () if isinstance(block, TextBlock))


@app.chat
async def chat(request, ctx):
    if not request.text:
        raise AgentError("The message is empty.", code="invalid_request", status_code=400)
    turn: dict[str, Any] = {}
    quote_order = quote_tool(ctx, turn)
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
    )
    final = last = failure = ""
    try:
        async for message in query(prompt=request.text, options=options):
            if isinstance(message, AssistantMessage):
                text = _text_of(message.content).strip()
                if getattr(message, "error", None):
                    # Claude Code's own account of why the run is failing
                    failure = text or str(message.error)
                elif text:
                    last = text
            elif isinstance(message, ResultMessage) and not message.is_error:
                final = str(message.result or "").strip()
    except Exception as err:
        raise AgentError(
            f"Claude Code could not run the pricing agent: {failure or err}",
            code="upstream_error",
            status_code=502,
        ) from err
    if "pause" in turn:
        # the tool asked a person: the turn pauses here, and runs again with the answer
        raise turn["pause"]
    return final or last or "I could not put a quote together just then. Could you say the order again?"


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8080)
