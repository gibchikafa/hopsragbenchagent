# Image inspector agent

Attach a picture and it says what the picture is -- its size, its format, its average
colour and the colour most of it is -- and sends back a grayscale copy.

One file, no model, so every answer is computed and an evaluation suite can state it
in advance. It is the smallest example of **image in, image out**, beside the
[data analyst](../data_analyst/), which takes a file and returns a chart and a CSV.

## Files

| | |
|---|---|
| `image_inspector_agent.py` | the agent |
| `evaluation/` | one suite, its library entries, its cases and the pictures they attach |
| `test_image_inspector_agent.py` | every evaluation case run in-process, plus what the agent refuses |

## What it shows of the protocol

- `input_modalities=["text", "image"]` on the `AgentApp`. The chat panel shows the
  attachment picker and sends a picture as an `image` part; the evaluation runner does the
  same with a task's attachments.
- `request.images` on the request: the parts of that kind, base64 with their media type.
- `AgentResponse.parts(TextContent(...), ImageContent(...))`: a reply of text and a picture.
  The picture is on the trial as an output part, shown on the run page and read back with
  `agents.runs.output_part(trial, 0)`.
- What it does **not** declare it is not sent. Attach a PDF to a task and run it against
  this agent, and the trial fails with `MODALITY_NOT_ACCEPTED` before the agent is called:
  the task asks for something the agent says it cannot read.

## Deploy

```python
import hopsworks

project = hopsworks.login()
agents = project.get_agent_serving()
agent = agents.deploy_agent(
    "image_inspector_agent.py",
    name="imageinspector",             # a serving name is alphanumeric only
    environment="imageinspector",
    requirements="requirements.txt",   # Pillow
    tracing={"enabled": True},  # an evaluation run needs the traces
)
agent.start(await_running=900)
```

Then open the deployment's chat panel and attach a picture.

## Evaluate it

```bash
export HOPSWORKS_HOST=https://...  HOPSWORKS_PROJECT=...  HOPSWORKS_API_KEY=...
python -m image_inspector.evaluation.apply --publish            # from the repository root
```

```python
agents = project.get_agent_serving()
agent = agents.get_agent("imageinspector")
run = agent.run(agents.suites.find("Describes the picture and returns it in gray")).wait()
for trial in run.trials():
    print(trial.status, trial.final_output, trial.output_parts)
```

Each case in `evaluation/tasks/describes_the_picture.jsonl` names a file beside it in an
`attachments` column. The loader attaches it to the task, and a run sends it on the first
turn the way the chat panel would. The suite's two checks:

- `contains` (**Describes the picture**): the exact sentence for that picture.
- `response_part` (**Returns it in gray**): the reply carried exactly one `image/png` part.

To grade what the returned picture *looks like*, add an `llm_judge` with `images` in its
`inputs`: it is shown the attached picture and the returned one. That needs a model that reads
images and an API key, which is why this suite does not include one.

## Run the tests

```bash
pip install "hopsworks[agents]" pillow pytest httpx
pytest test_image_inspector_agent.py
```
