"""The image inspector, in-process: the evaluation cases, and what it refuses.

Every case in `evaluation/` is run through the agent with FastAPI's test client,
its attachment sent as an image part the way the evaluation runner sends it, and
graded by the suite's own checks. A change to the agent that would fail the
suite fails here first, without a deployment or a run.
"""

from __future__ import annotations

import base64
import importlib.util
import mimetypes
import sys
from pathlib import Path

import pytest


pytest.importorskip("PIL")

from fastapi.testclient import TestClient  # noqa: E402


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))  # the repository root, for the shared loader

from chinook.evaluation.apply import expectations_of, load, load_tasks, turns_of  # noqa: E402


KIND = "image"


@pytest.fixture(scope="module")
def client():
    spec = importlib.util.spec_from_file_location(
        "image_inspector_agent", HERE / "image_inspector_agent.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return TestClient(module.app)


def part_for(path: Path) -> dict:
    """A file as the runner sends it to an agent that declares its modality."""
    return {
        "type": KIND,
        "media_type": mimetypes.guess_type(path.name)[0],
        "data": base64.b64encode(path.read_bytes()).decode(),
    }


def ask(client, text: str, *parts: dict):
    return client.post(
        "/v1/chat",
        json={
            "message": {
                "role": "user",
                "content": [{"type": "text", "text": text}, *parts],
            }
        },
    )


def cases() -> list[tuple[dict, list[dict], Path]]:
    library, suites = load(HERE / "evaluation")
    checks_by_name = {entry["name"]: entry["checks"] for entry in library}
    out = []
    for suite in suites:
        checks = [c for name in suite["evaluators"] for c in checks_by_name[name]]
        tasks_file = HERE / "evaluation" / suite["tasksFile"]
        for row in load_tasks(tasks_file):
            out.append((row, checks, tasks_file))
    return out


@pytest.mark.parametrize("case", cases(), ids=lambda case: case[0]["attachments"][0])
def test_the_case_passes_its_suites_checks(client, case):
    row, checks, tasks_file = case
    expectations = expectations_of(row, checks)
    attached = [part_for(tasks_file.parent / name) for name in row["attachments"]]
    response = ask(client, turns_of(row)[0], *attached)
    assert response.status_code == 200, response.text
    content = response.json()["message"]["content"]
    answer = "".join(p["text"] for p in content if p["type"] == "text")
    returned = [p for p in content if p["type"] != "text"]

    for check in checks:
        if check["type"] == "contains":
            assert expectations[check["name"]].lower() in answer.lower(), answer
        elif check["type"] == "response_part":
            matching = [
                p
                for p in returned
                if p["type"] == check.get("part_type", p["type"])
                and p.get("media_type", "").startswith(check.get("media_type", ""))
            ]
            low, high = check.get("min_count", 1), check.get("max_count")
            assert len(matching) >= low and (high is None or len(matching) <= high), (
                f"{check['name']}: {[p['type'] for p in returned]}"
            )
        else:
            raise AssertionError(f"no in-process grader for a {check['type']} check")


def test_the_manifest_says_what_it_takes(client):
    capabilities = client.get("/.well-known/hopsworks-agent.json").json()["capabilities"]["custom"]["hopsworks"]
    assert capabilities["input_modalities"] == ["text", KIND]
    assert capabilities["output_modalities"] == ["text", "image"]


def test_text_alone_gets_the_help(client):
    reply = ask(client, "hello").json()
    assert "Attach" in reply["message"]["content"][0]["text"]


def test_a_file_that_is_not_a_picture_is_refused_by_name(client):
    bad = {"type": "image", "media_type": "image/png", "data": base64.b64encode(b"nope").decode()}
    response = ask(client, "what is this?", bad)
    assert response.status_code == 400
    assert "could not read" in response.text


def test_the_gray_copy_is_the_same_size_and_gray(client):
    import io

    from PIL import Image

    path = HERE / "evaluation" / "tasks" / "blue_and_red.png"
    content = ask(client, "what is this?", part_for(path)).json()["message"]["content"]
    gray = Image.open(io.BytesIO(base64.b64decode(content[1]["data"])))
    assert (gray.size, gray.mode) == ((60, 40), "L")
