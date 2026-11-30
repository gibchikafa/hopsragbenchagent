"""The agent that calls another: takes an order and has the pricing agent quote it.

Calls no model. A real concierge would hand `pricing.as_tool(...)` to its model
with its other tools; here the handler calls `pricing.ask` itself, which is
what the tool does.

`remote_agent("pricing")` names an agent deployment of the same project. The
SDK finds it in the project's agent directory and calls it over A2A with this
deployment's own key, so there is no URL and no credential in this file. To
call an agent somewhere else, give its URL and the headers it wants:
`remote_agent("https://...", headers={...})`.

Three things the SDK does around the call, which this example lets you see:

- The pricing agent asks a person before a bulk discount. Its question pauses
  this agent's turn, so you answer it in the chat with the concierge.
- The handler runs again when you answer. The call to the pricing agent is
  the same one, so it follows the task it already opened: the order is quoted
  once.
- The pricing agent's turn is a child of this one in the trace.
"""

from hopsworks_agents.protocol import AgentApp, RemoteAgentError, remote_agent


#: The deployment name of `pricing_agent.py` in this project.
PRICING_AGENT = "pricing"

app = AgentApp(
    name="Concierge",
    description="Takes a furniture order and gets it quoted by the pricing agent.",
    suggested_prompts=["I would like 3 lamps and 2 desks", "8 chairs, please"],
)

pricing = remote_agent(PRICING_AGENT)

#: The same call, as a tool for a model: pass it to your framework's agent.
pricing_tool = pricing.as_tool(
    "plain",
    name="quote_order",
    description="Quote a price for a furniture order. Give the items and quantities, like '3 lamp, 2 desk'.",
)


@app.chat
async def chat(request, ctx):
    try:
        quote = await pricing.ask(request.text or "")
    except RemoteAgentError as err:
        return f"I could not get a quote just now ({err.code}): {err.message}"
    return f"Here is your quote. {quote}"


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8080)
