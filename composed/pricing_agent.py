"""The agent that is called: quotes a price for an order, and asks before a large discount.

Calls no model, so the example runs anywhere and shows only what it is about:
one Hopsworks agent used by another over A2A. Deploy it under the name
`pricing`; `concierge_agent.py` calls it by that name.

An order is words like `3 lamp, 2 desk`. A quote above `APPROVAL_ABOVE` gets
a bulk discount, which a person has to approve first: the turn pauses with
`ctx.interrupt`, and because the concierge called this agent with
`remote_agent`, the question reaches whoever is talking to the concierge.
"""

import re

from hopsworks_agents.protocol import AgentApp


PRICES = {"lamp": 40.0, "desk": 320.0, "chair": 150.0, "shelf": 90.0}
#: A quote above this gets the bulk discount, once a person approved it.
APPROVAL_ABOVE = 1000.0
BULK_DISCOUNT = 0.1

app = AgentApp(
    name="Pricing",
    description="Quotes a price for an order of furniture, given the items and quantities.",
    suggested_prompts=["3 lamp, 2 desk"],
)


def parse_order(text: str) -> dict[str, int]:
    """The items of an order and how many of each, from words like `3 lamp, 2 desk`."""
    order: dict[str, int] = {}
    for quantity, item in re.findall(r"(\d+)\s*x?\s*([a-z]+)", text.lower()):
        name = item.rstrip("s")
        if name in PRICES:
            order[name] = order.get(name, 0) + int(quantity)
    return order


@app.chat
async def chat(request, ctx):
    order = parse_order(request.text or "")
    if not order:
        return "I can quote lamps, desks, chairs and shelves: say how many of each."
    total = sum(PRICES[item] * quantity for item, quantity in order.items())
    lines = ", ".join(f"{quantity} {item}" for item, quantity in order.items())
    if total <= APPROVAL_ABOVE:
        return f"{lines}: {total:.2f} EUR."
    discounted = total * (1 - BULK_DISCOUNT)
    # The key names the action and its amount: the answer is for this
    # discount on this order, and for no other.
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
        return f"{lines}: {discounted:.2f} EUR, with the bulk discount."
    return f"{lines}: {total:.2f} EUR, without the bulk discount."


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8080)
