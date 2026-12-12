# Airbnb planner

The A2A project's [Airbnb planner multi-agent sample](https://github.com/a2aproject/a2a-samples/tree/main/samples/python/agents/airbnb_planner_multiagent) on Hopsworks: a planner that hands each request to an Airbnb agent or a weather agent over [A2A](https://a2a-protocol.org), each of which works through an MCP server.

```
planner ─┬─▶ airbnb    @openbnb/mcp-server-airbnb (npx, stdio): search, listing details
         └─▶ weather   weather_mcp.py (python, stdio): US forecasts and alerts
   A2A            MCP
```

| File | What it is |
|---|---|
| [`planner_agent.py`](planner_agent.py) | The sample's host agent. Its tools are the other two agents: `remote_agent(name).as_tool("claude_agents")`, described to Claude by each agent's card. |
| [`airbnb_agent.py`](airbnb_agent.py) | Searches Airbnb through the Airbnb MCP server. Asks the traveller when a search has no place or dates. |
| [`weather_agent.py`](weather_agent.py) | US forecasts and alerts through `weather_mcp.py`. |
| [`weather_mcp.py`](weather_mcp.py) | The sample's weather MCP server: three tools over the National Weather Service. |
| [`claude_run.py`](claude_run.py) | The Claude Agent SDK run the three agents share. |

## How the sample maps

| Sample | Here |
|---|---|
| Three processes on `localhost:10001`, `:10002`, `:8083`, wired by `AIR_AGENT_URL` and `WEA_AGENT_URL` | Three agent deployments in one project. The planner names the others (`airbnb`, `weather`) and the SDK finds them in the project's agent directory. |
| `AgentCard`, `A2AStarletteApplication`, `DefaultRequestHandler`, `InMemoryTaskStore` and an `AgentExecutor` per agent | `AgentApp`: the card, the A2A routes, the executor and the task store come with it. The skills on the cards are the sample's. |
| No credentials between the agents | The planner calls with its deployment's own key; every request passes the project's authenticator. |
| Host agent: one `send_message(agent_name, task)` tool over the A2A client, a roster built from the cards | One tool per remote agent from `as_tool`, its description built from the card on the first turn. |
| Task and context ids per agent in ADK session state | Kept by the SDK: a call that resumes a paused turn follows the task it opened. |
| Airbnb agent answers in a structure with `status: input_required` | The agent asks with `ctx.interrupt`; the task goes to `INPUT_REQUIRED` and the question appears in the planner's chat. |
| `MCPToolset` (ADK) and `langchain-mcp-adapters` over stdio | The Claude Agent SDK's own stdio MCP servers, started per turn. |
| `geopy` for city coordinates | The same Nominatim lookup over `httpx`, so nothing has to be installed. |
| Gradio chat on port 8083 | The Hopsworks chat panel; agent and tool calls show as progress chips. |
| Gemini through ADK, LangGraph and LiteLLM | Claude through the Claude Agent SDK, in all three. |

The sample mixes frameworks to show that A2A does not care, and that holds here: the three deployments share nothing but the protocol, and `as_tool` also makes tools for LangGraph, LlamaIndex and the OpenAI Agents SDK.
They are all Claude Agent SDK agents because it speaks stdio MCP natively and runs on the Claude Code login a deployment can be given, so the example needs no API key and no extra package.

## Deploy

All three in the same project, from git, because the agents import `claude_run.py` and the weather agent starts `weather_mcp.py`: a git-backed deployment has the whole folder beside the entry.
Give them database access (a memory policy does), so tasks, paused questions and the record of what the planner asked are kept in the project's online database.

```python
import hopsworks

project = hopsworks.login()
agents = project.get_agent_serving()
source = dict(
    git_url="https://github.com/<you>/hopsragbenchagent.git", git_provider="GitHub", git_branch="main",
    environment="python-agent-pipeline", framework="claude_agents", chat_config="hopsworks",
    memory={"enabled": True, "long_term": True, "search": {"enabled": False}},
    tracing={"enabled": True},
)

for name in ("weather", "airbnb"):
    agents.deploy_agent(f"airbnb_planner/{name}_agent.py", name=name, **source).start()
planner = agents.deploy_agent("airbnb_planner/planner_agent.py", name="airbnbplanner", **source)
planner.start()
```

The agent image has what the example needs: Node for `npx`, the `mcp` package, `claude-agent-sdk`.
The pods need to reach `registry.npmjs.org`, `www.airbnb.com`, `api.weather.gov` and `nominatim.openstreetmap.org`.

The runtime is the Claude Code CLI bundled with `claude-agent-sdk`.
It signs in with `ANTHROPIC_API_KEY`, set as a global user environment variable so every deployment inherits it, or with the Claude Code login the deployment form connects.

| Variable | Description |
|---|---|
| `AIRBNB_PLANNER_MODEL` | The model the three agents run on. Default `sonnet`, an alias the bundled Claude Code resolves. |
| `AIRBNB_PLANNER_AGENTS` | The deployment names the planner hands requests to, comma-separated. Default `airbnb,weather`. Another A2A agent in the project becomes a tool by adding its name. |

## Try it

Open the planner's chat panel. The first two are the sample's questions.

- `Tell me about weather in LA, CA` goes to the weather agent.
- `Please find a room in LA, CA, June 20-25, 2027, two adults` goes to the Airbnb agent, and comes back with links to listings.
- `Find me a place to stay in Seattle, WA and tell me what the weather is like there` needs both, and has no dates: the Airbnb agent asks for them, and its question appears in the planner's chat. Answer it, and the search follows.

Each agent also answers by itself, in its own chat panel or to any A2A client: the card is at `/.well-known/agent-card.json` under the deployment's address.

## What is real

Everything: the listings are what Airbnb's site returns at that moment and the forecasts are the National Weather Service's, which covers the United States only.
The Airbnb MCP server is started with `--ignore-robots-txt`, as in the sample; drop the flag in `airbnb_agent.py` to have it respect Airbnb's `robots.txt`, which then refuses most searches.

## Agents outside the project

Give a URL and the headers it asks for instead of a name: `remote_agent("https://...", headers={"Authorization": ...})`.
The sample's own warning applies to those: a card, a message or an artifact from an agent you do not run is untrusted input, and `planner_agent.py` puts card text into a tool description that the model reads.
