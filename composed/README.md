# Composed agents

Two agents, one calling the other over [A2A](https://a2a-protocol.org): a `concierge` that takes a furniture order, and a `pricing` agent that quotes it.
Neither calls a model, so the example shows only the composition.

| File | What it is |
|---|---|
| [`pricing_agent.py`](pricing_agent.py) | The agent that is called. Quotes an order, and asks a person before a bulk discount. |
| [`concierge_agent.py`](concierge_agent.py) | The agent that calls it, with `remote_agent("pricing")`. |

## Deploy

Both in the same project, the pricing agent under the name the concierge calls it by.
Give them database access (a memory policy does), so tasks, paused questions and the record of what the concierge asked are kept in the project's online database.

```python
import hopsworks

project = hopsworks.login()
agents = project.get_agent_serving()
memory = {"enabled": True, "long_term": True, "search": {"enabled": False}}

pricing = agents.deploy_agent("composed/pricing_agent.py", name="pricing", memory=memory)
pricing.start()
concierge = agents.deploy_agent("composed/concierge_agent.py", name="concierge", memory=memory)
concierge.start()
```

## Try it

Open the concierge's chat panel.

- `3 lamps and 2 desks` comes back quoted: the concierge found `pricing` in the project's agent directory and called it with its own key.
- `8 chairs` is above the discount limit. The pricing agent asks whether to apply the bulk discount, and the question appears in the concierge's chat, because a question of the remote agent pauses the calling turn. Answer it, and the quote follows.

When you answer, the concierge's handler runs again from the start.
It calls the pricing agent again, with the same message, and the SDK follows the task that call already opened: the pricing agent's task list shows one task, not two.
In the trace, the pricing agent's turn is a child span of the concierge's.

## What to change for a real agent

Hand the pricing agent to your model as a tool instead of calling it yourself:

```python
tools = [
    pricing.as_tool(
        "langgraph",
        description="Quote a price for a furniture order. Give the items and quantities.",
    ),
    *app.memory_tools("langgraph"),
]
```

To call an agent outside the project, give its URL and the headers it asks for: `remote_agent("https://...", headers={"Authorization": ...})`.
