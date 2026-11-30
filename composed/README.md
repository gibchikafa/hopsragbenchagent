# Composed agents

Two Claude Agent SDK agents, one calling the other over [A2A](https://a2a-protocol.org): a `concierge` that talks to the customer, and a `pricing` agent that quotes orders.

| File | What it is |
|---|---|
| [`pricing_agent.py`](pricing_agent.py) | The agent that is called. Claude reads the order and calls one tool, `quote_order`; the prices and the discount rule are code. Asks a person before a bulk discount. |
| [`concierge_agent.py`](concierge_agent.py) | The agent that calls it. Its one tool is the pricing agent: `remote_agent("pricing").as_tool("claude_agents")`. |

Both switch every built-in Claude Code tool off and keep only their own tool, on an in-process MCP server.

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

The runtime is the Claude Code CLI bundled with `claude-agent-sdk`.
It signs in with `ANTHROPIC_API_KEY`, set as a global user environment variable so every deployment inherits it, or with the Claude Code login the deployment form connects.

| Variable | Description |
|---|---|
| `COMPOSED_CLAUDE_MODEL` | The model both agents run on. Default `sonnet`, an alias the bundled Claude Code resolves. |

## Try it

Open the concierge's chat panel.

- `I would like 3 lamps and 2 desks` comes back quoted: the concierge found `pricing` in the project's agent directory and called it with its own key.
- `How much for eight chairs?` is above the discount limit. The pricing agent asks whether to apply the bulk discount, and the question appears in the concierge's chat, because a question of the remote agent pauses the calling turn. Answer it, and the quote follows.

## What happens around the question

A pause is two tool calls deep here, and neither framework layer would carry it by itself: the Agent SDK turns an exception raised in a tool into a message for the model.

- **In the pricing agent**, `quote_order` asks with `ctx.interrupt`, which pauses a turn by raising. The tool keeps the pause, tells Claude to end its reply, and the handler raises it once the run is over.
- **In the concierge**, the tool made by `as_tool` does the same by itself: it tells Claude the person is being asked, and the turn pauses when the handler returns.

When you answer, the concierge's turn runs again from the start.
Claude calls the tool again, likely in other words, and the SDK follows the task that call already opened by its place in the turn: the pricing agent's task list shows one task for the order, not two.
The answer is passed on, the pricing agent's turn runs again in the same way, and this time `ctx.interrupt` returns the answer.

In the trace, the pricing agent's turn is a child span of the concierge's.

## Calling an agent outside the project

Give its URL and the headers it asks for: `remote_agent("https://...", headers={"Authorization": ...})`.
