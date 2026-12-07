# Audio inspector agent

Attach a WAV recording and it says what the recording is -- how long, at what rate, how
many channels, how loud at its peak, and the pitch of its main tone -- in text.

One file, no model, so every answer is computed and an evaluation suite can state it
in advance. It is the smallest example of **audio in, text out**, beside the
[data analyst](../data_analyst/), which takes a file and returns a chart and a CSV.

## Files

| | |
|---|---|
| `audio_inspector_agent.py` | the agent |
| `evaluation/` | one suite, its library entries, its cases and the recordings they attach |
| `test_audio_inspector_agent.py` | every evaluation case run in-process, plus what the agent refuses |

## What it shows of the protocol

- `input_modalities=["text", "audio"]` on the `AgentApp`. The chat panel shows the
  attachment picker and sends a WAV recording as an `audio` part; the evaluation runner does the
  same with a task's attachments.
- `request.audio_clips` on the request: the parts of that kind, base64 with their media type.
- A text-only reply to a message that was not text. The suite checks that too: a
  `response_part` check with `min_count` and `max_count` of 0 passes only when the reply carried
  no picture, recording or file.
- What it does **not** declare it is not sent. Attach a PDF to a task and run it against
  this agent, and the trial fails with `MODALITY_NOT_ACCEPTED` before the agent is called:
  the task asks for something the agent says it cannot read.

## Deploy

```python
import hopsworks

project = hopsworks.login()
agents = project.get_agent_serving()
agent = agents.deploy_agent(
    "audio_inspector_agent.py",
    name="audioinspector",             # a serving name is alphanumeric only
    environment="audioinspector",
    tracing={"enabled": True},  # an evaluation run needs the traces
)
agent.start(await_running=900)
```

Then open the deployment's chat panel and attach a WAV recording.

## Evaluate it

```bash
export HOPSWORKS_HOST=https://...  HOPSWORKS_PROJECT=...  HOPSWORKS_API_KEY=...
python -m audio_inspector.evaluation.apply --publish            # from the repository root
```

```python
agents = project.get_agent_serving()
agent = agents.get_agent("audioinspector")
run = agent.run(agents.suites.find("Describes the recording")).wait()
for trial in run.trials():
    print(trial.status, trial.final_output, trial.output_parts)
```

Each case in `evaluation/tasks/describes_the_recording.jsonl` names a file beside it in an
`attachments` column. The loader attaches it to the task, and a run sends it on the first
turn the way the chat panel would. The suite's two checks:

- `contains` (**Describes the recording**): the exact sentence for that recording.
- `response_part` (**Answers in text only**): the reply carried no parts.

A judge is not shown audio (nothing transcribes it for one), so a recording is graded by
what the agent says about it, or by a `python` check, whose `ctx.attachments` carries the bytes.

## Run the tests

```bash
pip install "hopsworks[agents]" pytest httpx
pytest test_audio_inspector_agent.py
```
