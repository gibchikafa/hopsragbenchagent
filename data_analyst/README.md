# Data analyst agent

An agent that takes a file and gives back a picture. You attach a CSV and ask an
aggregate question -- "total revenue by region", "average units per product", "how
many orders by month", "describe the data" -- and it answers with three parts: a text
summary, a PNG chart and a CSV of the aggregated rows. It asks who it is talking to
first, and keeps what you tell it about yourself and what you analysed for next
time, without being told to.

No model in it, on purpose. Every example here that calls a model makes the reply
depend on what the model felt like saying; this one is about the protocol between a
caller and an agent when the message is more than text, and a reply that is the same
every time is what makes that protocol checkable: by the tests in this folder, and by
an evaluation suite with checks that call no judge. Swap `_plan` and `_summary` for a
model-backed analysis and the plumbing stays.

## Files

| File | Purpose |
|---|---|
| `data_analyst_agent.py` | The agent: reads the table, answers the question, returns text + PNG + CSV, served by `AgentApp` with the SDK's managed memory |
| `sample_sales.csv` | A table to try it with: twenty orders across four regions, three products and three months |
| `test_data_analyst_agent.py` | The agent in-process, with FastAPI's test client and memory on SQLite: the manifest, both ways a file arrives, the reply's parts, the stream, the email question, a returning person, remember/recall/forget/search |
| `evaluation/` | Four suites and an online evaluator, no judge anywhere: the numbers, the table across turns, the email question, the memory commands. See [its README](evaluation/README.md) |
| `test_evaluation_cases.py` | Every evaluation case run through the agent in-process and graded with its suite's checks, so a change that would fail a suite fails here first |

## What it shows of the protocol

- **Modalities are declared on the app** -- `input_modalities=["text", "file"]`,
  `output_modalities=["text", "image", "file"]` -- and the manifest carries them.
  That is what makes the chat panel offer an attachment picker and render a returned
  image inline and a returned file as a download; a client of your own reads the same
  manifest. The panel only offers kinds the agent declared.
- **Parts are read off the request**: `request.text` joins the text parts;
  `request.files`, `request.images` and `request.audio_clips` are the rest, each
  base64 in `.data` with a `.media_type` (a file part also has a `.name`).
- **Parts are returned** with `AgentResponse.parts(TextContent(...), ImageContent(...),
  FileContent(...))`. From a `@stream` handler the text goes out as deltas and the
  binary parts travel only in the completed reply, so the completed reply carries the
  whole text again: a client that joins the deltas and one that reads the completed
  message have to agree.
- **Steps are reported** with `ctx.emit_event` around reading, aggregating and
  rendering, which the panel shows as chips and the trace records on the turn.

### How a file reaches the agent

Two ways, and the agent reads both:

| Sender | A CSV arrives as |
|---|---|
| A client posting to `/v1/chat`, an evaluation task, `agent.chat` from the SDK | a `file` part: `{"type": "file", "name": "sales.csv", "media_type": "text/csv", "data": "<base64>"}` |
| The Hopsworks chat panel | text, inlined into the message: `--- Attached file: sales.csv ---` … `--- End of sales.csv ---` |

The panel inlines anything with a text extension (`.csv`, `.tsv`, `.json`, `.md`,
`.py`, …, up to 256 KB) so that an agent which declared only `text` can still be
handed a file; images, audio and other binaries go as parts, up to 5 MB each, and
only when the agent declared that modality. An agent that wants a table from the
panel therefore parses the inlined block too; `ATTACHED_FILE` in the agent is the
panel's format.

## Memory

The agent uses the SDK's memory service, `ManagedMemoryService`, in the three tiers
the other examples use, with no model driving any of them:

| Tier | What it holds here | How |
|---|---|---|
| Working memory | The conversation, and the table it is about | The turns are the SDK's; the table is kept beside them in `session` scope with `ctx.remember(..., scope="session")`, so "and by product?" needs no re-attach and a restart or a second replica sees the same table |
| Short-term memory | Older turns, folded into a rolling summary | `summarize=fold`, a rule that keeps one line per question and drops the inlined attachments, which would otherwise sit in the summary at full length |
| Long-term memory | The person's last table (the CSV itself when under 60 KB), their last question, and their notes | `user` scope, keyed by the person: `ctx.remember` / `ctx.recall` / `ctx.forget`; `memory.search` reads their earlier conversations |

### Who it is talking to

Long-term memory is keyed by a person, and an introduction is what names them: "Hi,
I'm Dana, dana@example.com". The address becomes the subject (`ctx.rebind_subject`),
and it wins over what the client asserted -- the Hopsworks chat panel asserts the
logged-in username on every request, and someone who then says who they are has said
it more precisely than the login did. That is also what fills the Subject column in
the deployment's trace list and what the panel's Memory tab follows. A conversation
that never says who it is with is asked once, as the other examples ask; a client with
a login that asserts a real subject (`agent.chat(text, subject="dana@example.com")`)
is never asked.

### What it remembers, and when it recalls

The agent decides. Nobody says "remember":

| You say | It keeps, under you |
|---|---|
| `Hi, I'm Dana, I work at Hopsworks` | `name: Dana`, `employer: Hopsworks` |
| `I live in Oslo` / `I'm from Oslo` | `location: Oslo` |
| `I'm a data scientist` | `role: data scientist` |
| `I prefer line charts` | `preference: line charts` |
| `my fiscal year is April` | `fiscal_year: April` |
| a table, and a question about it | `last_table`, and the table itself when under 60 KB |

And nobody says "recall". On a later turn, in this conversation or the next:

| You say | It answers from memory |
|---|---|
| `dana@example.com` (a new conversation) | `Welcome back, Dana. Last time you analysed sales.csv (20 rows); I still have it.` |
| `where do I work?` / `where do I live?` | `You work at Hopsworks.` |
| `what's my fiscal year?` | `Your fiscal year is April.` |
| `who am I?` | `You are Dana (dana@example.com).` |
| `what do you know about me?` | every fact, and the last table |
| `what did I ask last time?` | the last question and its table |

Each is the SDK's own call under the person: `ctx.remember` to keep, `ctx.state` and
`ctx.recall` to read back, `ctx.rebind_subject` to say whose. `forget my employer` /
`forget everything` erase (`ctx.forget`), and `search <words>` looks through earlier
conversations (`memory.search`, keyword matching since no embedder is configured). The
explicit `remember <key>: <value>` and `recall <key>` forms still work for a fact the
rules would not pick up.

The transcript itself records that a file arrived, never its bytes: the panel inlines
a CSV into the message, and the fold above is what keeps it out of the summary.

## Governed metrics from the semantic layer

Set `DATA_ANALYST_SEMANTIC_PROJECT` to the name of a semantic project and the analyst also answers from its metrics, with the semantic layer tools of the agent SDK:

```python
from hopsworks_agents.protocol import semantic_tools

METRIC_TOOLS = {tool.__name__: tool for tool in semantic_tools("plain", SEMANTIC_PROJECT)}
```

| Ask | Tool called | Reply |
|---|---|---|
| "what metrics are there" | `list_metrics` | the metrics, and a CSV of them |
| "revenue by country" | `get_dimensions`, `query_metrics` | summary, bar chart, CSV |
| "revenue by month" | `get_dimensions`, `query_metrics` on `metric_time__month` | summary, line chart, CSV |
| "what is the revenue" | `query_metrics` | the total |
| "how is revenue by country computed" | `get_metrics_compiled_sql` | the SQL |

- A metric is found by its name or its label, the longest one the question spells: "revenue per order" is `revenue_per_order`, not `revenue`.
- A dimension is found by its whole name first: "customer country" is `customer__country`, and "customer fiscal year" is `customer__fiscal_year`, not the calendar year. The part after the entity is enough only when one dimension ends with it; "country", with a customer's and a supplier's to choose from, is asked back. A period of `metric_time` is meant only when no dimension is named.
- A breakdown the metric does not have is said, with the ones it has; the total is never given in its place.
- A query asks for one group more than the 1,000 it shows, and that extra row is what proves there are more: the summary then claims no count and no lowest. When only the semantic layer's own row limit was reached, it says there may be more.
- Group names stay the text they are, so `001` and `01` are two groups. Values are ranked and shown as exact numbers, not floats, and a group with no value is counted but not ranked.
- A time series that may be partial gives its highest and lowest as those of the periods returned.
- A metric or dimension list the tool cut is said to be the first entries of a longer one, and a breakdown missing from a cut list is not called unavailable.
- With a cut list a match must be unequivocal: a metric named alone ("what is revenue", but not "total revenue" or "revenue per order", which may be longer names), a dimension by its whole name. "net revenue" beside a visible `revenue`, or "customer country" beside a visible `supplier__country`, is asked back, since the name meant may be past the cut.
- An identifier typed out is taken as typed. `total_revenue` is that metric and never the `revenue` inside it; `order__order_ts__hour` and `order__order_ts__extract_month` are passed on as group-bys unchanged. A typed metric name is matched against names before labels, so `net_revenue` is never another metric labelled "Net Revenue". A dimension typed bare takes the grain beside it ("order__order_ts per week"), and two dimensions in one question are asked back: one breakdown per answer.
- Periods finer than a day keep their time of day in the text and the chart. The CSV keeps the group keys exactly as the semantic layer returned them.
- The example does not filter. A condition in the question ("revenue for completed orders", "where order__status = 'completed'") is quoted back with the suggestion to break the metric down by that dimension; the unfiltered number is never given in its place.
- A metric name typed with its underscores or in backticks is taken before any label, also a longer one that reads across it ("Net Revenue by Month").
- When the SQL of a metric cannot be compiled, the tool's sentence is passed on as text, not in a SQL block.
- In prose, a named time dimension takes the grain asked for ("order ts per week" is `order__order_ts__week`), a grain it does not have is said, and words that are not a grain, such as "extract month", are not guessed at.
- The calendar is meant only when nothing else is named: "by year" is `metric_time__year`, "by customer fiscal year" without such a dimension is not.
- What a tool says about its rows after them, such as an older build having answered, is split off with the SDK's `split_notes` and passed on as a caveat. An answer cut before its first row is said to be too large, not empty.

Set the variable as a global user environment variable, as the other examples set their keys, so the deployment inherits it. Without it the analyst behaves as before and calls no tool. It needs an agent image whose SDK has `semantic_tools`; on an older one the variable is ignored.

## Deploy

```python
import hopsworks

project = hopsworks.login()
agents = project.get_agent_serving()
agent = agents.deploy_agent(
    "data_analyst_agent.py",
    name="dataanalyst",             # a serving name is alphanumeric only
    environment="data_analyst",
    # Priced, or every traced turn costs 0.0 -- free and unpriced read the
    # same. List prices per million tokens for the model the analyst runs; change them
    # when you change the model.
    tracing={"enabled": True,
             "input_token_price_per_million_tokens": 2.0,
             "output_token_price_per_million_tokens": 8.0},
)
agent.start(await_running=900)   # the first start builds the environment
```

Or with the CLI: `hops agent create data_analyst_agent.py --name dataanalyst --environment data_analyst && hops agent start dataanalyst`.

Then open the deployment's chat panel, attach `sample_sales.csv` and ask
"total revenue by region".

## Talk to it from Python

```python
import base64

csv = open("sample_sales.csv").read()
# The chat panel's form, which agent.chat can send as text. `subject` is the
# person; without it the agent asks for an email address first.
reply = agent.chat(
    f"total revenue by region\n\n--- Attached file: sales.csv ---\n{csv}\n--- End of sales.csv ---",
    subject="dana@example.com",
)
print(reply.text)                                  # the summary and the table
[p["type"] for p in reply.parts]                   # ["text", "image", "file"]
png = base64.b64decode(next(p for p in reply.parts if p["type"] == "image")["data"])
open("chart.png", "wb").write(png)
agent.chat("and by product?", conversation_id=reply.conversation_id, subject="dana@example.com")
agent.chat("remember fiscal year: starts in April", subject="dana@example.com")
agent.chat("what do you remember", subject="dana@example.com")
```

A client of your own posts the file as a part instead, to `agent.url` with the
serving credential:

```python
requests.post(f"{agent.url}/v1/chat", headers=auth, json={
    "subject": "dana@example.com",
    "message": {"role": "user", "content": [
        {"type": "text", "text": "average units per product"},
        {"type": "file", "name": "sales.csv", "media_type": "text/csv",
         "data": base64.b64encode(csv.encode()).decode()},
    ]},
})
```

## Evaluate it

The suites are in [`evaluation/`](evaluation/): six of them plus an evaluator for
live traffic, all `contains`, `regex` and the part checks, since the agent is
deterministic and calls no model. Create and freeze them, then run one against the deployment:

```bash
export HOPSWORKS_HOST=https://...  HOPSWORKS_PROJECT=...  HOPSWORKS_API_KEY=...
python -m data_analyst.evaluation.apply --publish            # from the repository root
python -m data_analyst.evaluation.sample --agent dataanalyst   # grade real traffic
```

```python
agents = project.get_agent_serving()
agent = agents.get_agent("dataanalyst")
run = agent.run(agents.suites.find("Answers the numbers")).wait()
```

Most cases carry the table inlined in the question, the way the chat panel attaches
a text file. **Returns the chart and the numbers** attaches `sample_sales.csv` to the
task instead (an `attachments` column in the tasks file), and grades what the reply
carried back beyond text:

```python
from hopsworks_agents.eval.sdk import check

suite = agents.suites.create("Chart and numbers", checks=[
    check("response_part", "returns_the_chart", part_type="image", media_type="image/png"),
    check("file_part_contains", "returns_the_numbers", media_type="text/csv"),
])
task = agents.tasks.create("case-60@eval.example -- total revenue by region")
task.attach("sample_sales.csv")                    # typed text/csv from its name
agents.tasks.add_to_suite(task, suite, expectations={"returns_the_numbers": "East,2775"})
run = agent.run(agents.suites.publish(suite)).wait()
trial = run.trials()[0]
trial.output_parts                                 # [{"type": "image", ...}, {"type": "file", ...}]
agents.runs.output_part(trial, 0)                  # the PNG the agent returned
```

Every case names its person in the question (`case-01@eval.example -- total revenue by
region`) so the identity gate is passed inside the trial, and every case also runs
in-process in `test_evaluation_cases.py`.

## Run the tests

```bash
pip install "hopsworks[agents,agents-memory]" matplotlib pytest httpx
pytest test_data_analyst_agent.py
```

Memory runs on SQLite in the tests (`DATA_ANALYST_MEMORY_URL`); in a deployment the
service reads the project database from the `MYSQL_*` variables the platform injects.
