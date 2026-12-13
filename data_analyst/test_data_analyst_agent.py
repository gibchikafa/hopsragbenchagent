"""The data analyst agent, run in-process with FastAPI's test client.

The agent is the multimodal template: a table in as a file part or as the
chat panel's inlined block, a text summary, a PNG and a CSV out. These cases
pin what a copy of it can rely on -- the manifest, both ways a file arrives,
the parts of a reply, the follow-up without a re-attach, the refusal by name
and the streamed shape -- so a change to the protocol that breaks the
template breaks here, not in a deployment.

Memory runs on SQLite here (`DATA_ANALYST_MEMORY_URL`), the same managed
service the deployment points at the project database. Most cases assert a
`subject` on the request, the way a client with a login does, so the agent
does not ask who it is talking to; the identity cases send none and go
through the email question.

Needs the `hopsworks[agents,agents-memory]` package plus pandas and matplotlib:

    pip install "hopsworks[agents,agents-memory]" matplotlib pytest httpx
    pytest test_data_analyst_agent.py
"""

from __future__ import annotations

import base64
import importlib.util
import json
import os
import sys
import tempfile
from pathlib import Path

import pytest


pytest.importorskip("pandas")
pytest.importorskip("matplotlib")

from fastapi.testclient import TestClient  # noqa: E402


AGENT = Path(__file__).resolve().parent / "data_analyst_agent.py"
SUBJECT = "tester@example.com"

SALES = (
    "region,product,revenue,units,order_date\n"
    "North,widget,500,5,2026-01-03\n"
    "North,gadget,700,2,2026-02-10\n"
    "South,widget,300,3,2026-01-15\n"
    "East,gadget,450,1,2026-02-20\n"
    "East,widget,150,2,2026-03-01\n"
)


@pytest.fixture(scope="module")
def example():
    # One SQLite database for the module: the agent builds its memory at import.
    memory_dir = tempfile.mkdtemp(prefix="data_analyst_memory_")
    os.environ["DATA_ANALYST_MEMORY_URL"] = f"sqlite:///{memory_dir}/memory.db"
    spec = importlib.util.spec_from_file_location("data_analyst_agent", AGENT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def client(example):
    return TestClient(example.app)


def message(
    text: str,
    *parts: dict,
    conversation_id: str | None = None,
    subject: str | None = SUBJECT,
) -> dict:
    body = {
        "message": {"role": "user", "content": [{"type": "text", "text": text}, *parts]}
    }
    if conversation_id:
        body["conversation_id"] = conversation_id
    if subject:
        body["subject"] = subject
    return body


def csv_file(text: str, name: str = "sales.csv") -> dict:
    return {
        "type": "file",
        "name": name,
        "media_type": "text/csv",
        "data": base64.b64encode(text.encode()).decode(),
    }


def inlined(text: str, name: str = "sales.csv") -> str:
    """How the Hopsworks chat panel attaches a text file."""
    return f"--- Attached file: {name} ---\n{text}\n--- End of {name} ---"


def parts_by_type(reply: dict) -> dict[str, list[dict]]:
    grouped: dict[str, list[dict]] = {}
    for part in reply["message"]["content"]:
        grouped.setdefault(part["type"], []).append(part)
    return grouped


def decoded_csv(part: dict) -> list[list[str]]:
    rows = base64.b64decode(part["data"]).decode().strip().splitlines()
    return [row.split(",") for row in rows]


def parse_sse(body: str) -> list[tuple[str, dict]]:
    events = []
    for frame in body.strip().split("\n\n"):
        event, data = None, None
        for line in frame.split("\n"):
            if line.startswith("event: "):
                event = line[len("event: ") :]
            elif line.startswith("data: "):
                data = json.loads(line[len("data: ") :])
        events.append((event, data))
    return events


def test_the_manifest_declares_a_file_in_and_an_image_and_a_file_out(client):
    manifest = client.get("/.well-known/hopsworks-agent.json").json()
    capabilities = manifest["capabilities"]
    assert capabilities["input_modalities"] == ["text", "file"]
    assert capabilities["output_modalities"] == ["text", "image", "file"]
    # What makes the chat panel show the attachment picker at all.
    assert capabilities["attachments"] is True
    assert capabilities["streaming"] is True
    assert capabilities["tool_events"] is True
    # Memory is served by the SDK: the panel's Memory tab reads these.
    assert capabilities["conversation_history"] is True
    memory = capabilities["memory"]
    assert memory["summary"] is True, "short-term memory: the rule-based fold"
    assert memory["state"] is True, "long-term memory: remember/recall under the person"


def test_a_csv_file_part_is_answered_with_text_a_chart_and_the_numbers(client):
    response = client.post(
        "/v1/chat", json=message("total revenue by region", csv_file(SALES))
    )
    assert response.status_code == 200, response.text
    reply = response.json()
    parts = parts_by_type(reply)
    assert set(parts) == {"text", "image", "file"}, reply["message"]["content"]

    text = parts["text"][0]["text"]
    assert text.startswith(
        "Sum of revenue by region, from 5 rows of sales.csv: 3 groups."
    )
    assert "Highest: North (1200)" in text
    assert "Lowest: South (300)" in text

    image = parts["image"][0]
    assert image["media_type"] == "image/png"
    assert base64.b64decode(image["data"])[:8] == b"\x89PNG\r\n\x1a\n"

    file = parts["file"][0]
    assert file["name"] == "sum_revenue_by_region.csv"
    assert file["media_type"] == "text/csv"
    assert decoded_csv(file) == [
        ["region", "revenue"],
        ["North", "1200"],
        ["East", "600"],
        ["South", "300"],
    ]

    # The turn reports its own usage, and the steps it took.
    assert reply["usage"]["output_tokens"] > 0
    assert [e["name"] for e in reply["metadata"]["tool_events"]] == [
        "load_table",
        "aggregate",
        "aggregate",
        "render_chart",
        "render_chart",
    ]


def test_the_chat_panels_inlined_attachment_is_read_the_same_way(client):
    body = message(f"average units per product\n\n{inlined(SALES)}")
    reply = client.post("/v1/chat", json=body).json()
    parts = parts_by_type(reply)
    assert set(parts) == {"text", "image", "file"}
    rows = decoded_csv(parts["file"][0])
    assert rows[0] == ["product", "units"]
    # The CSV carries what pandas computed, at full precision; the text rounds.
    assert [(r[0], float(r[1])) for r in rows[1:]] == [
        ("widget", pytest.approx(10 / 3)),
        ("gadget", 1.5),
    ]
    text = parts["text"][0]["text"]
    assert "Average of units by product" in text
    assert "| widget | 3.33 |" in text
    # The question the agent answered is the text without the attachment.
    assert "Attached file" not in text


def test_a_follow_up_in_the_conversation_needs_no_re_attach(client):
    first = client.post(
        "/v1/chat", json=message("describe the data", csv_file(SALES))
    ).json()
    parts = parts_by_type(first)
    assert set(parts) == {"text", "file"}, (
        "describe answers with text and a CSV, no chart"
    )
    assert "5 rows, 5 columns" in parts["text"][0]["text"]

    follow_up = message(
        "how many units by region", conversation_id=first["conversation_id"]
    )
    reply = client.post("/v1/chat", json=follow_up).json()
    parts = parts_by_type(reply)
    assert set(parts) == {"text", "image", "file"}
    assert decoded_csv(parts["file"][0])[0] == ["region", "units"]
    assert "Count of units by region" in parts["text"][0]["text"]


def test_a_date_column_gives_a_line_in_time_order(client):
    reply = client.post(
        "/v1/chat", json=message("total revenue by order_date", csv_file(SALES))
    ).json()
    rows = decoded_csv(parts_by_type(reply)["file"][0])
    assert [r[0] for r in rows[1:]] == [
        "2026-01-03",
        "2026-01-15",
        "2026-02-10",
        "2026-02-20",
        "2026-03-01",
    ], "time on the x axis is sorted by time, not by value"


def test_by_month_buckets_a_date_column(client):
    """ "By month" names no column; with a date column it is a period of that."""
    reply = client.post(
        "/v1/chat", json=message("how many orders by month", csv_file(SALES))
    ).json()
    parts = parts_by_type(reply)
    assert set(parts) == {"text", "image", "file"}
    rows = decoded_csv(parts["file"][0])
    assert rows[0][0] == "month"
    assert [(r[0], r[1]) for r in rows[1:]] == [
        ("2026-01", "2"),
        ("2026-02", "2"),
        ("2026-03", "1"),
    ]


def test_a_question_with_no_group_picks_the_coarsest_category(client):
    """ "total revenue" on its own groups by the non-numeric column with fewest values."""
    reply = client.post(
        "/v1/chat", json=message("total revenue", csv_file(SALES))
    ).json()
    text = parts_by_type(reply)["text"][0]["text"]
    # product has two values, region three, order_date five.
    assert text.startswith("Sum of revenue by product"), text


def test_a_column_the_table_does_not_have_is_refused_by_name(client):
    response = client.post(
        "/v1/chat", json=message("total revenue by planet", csv_file(SALES))
    )
    assert response.status_code == 400
    error = response.json()["detail"]
    assert error["code"] == "unknown_column"
    assert "planet" in error["message"]
    assert "region" in error["message"], "the refusal lists the columns there are"


def test_a_question_before_any_table_gets_the_help_text(client):
    reply = client.post(
        "/v1/chat",
        json=message("total revenue by region", subject="nobody@example.com"),
    ).json()
    parts = parts_by_type(reply)
    assert set(parts) == {"text"}
    assert parts["text"][0]["text"].startswith("Attach a CSV"), parts["text"][0]["text"]


# ── identity and memory ───────────────────────────────────────────────────


def test_without_a_subject_the_agent_asks_for_an_email_and_keeps_the_table(client):
    """The other examples ask who they are talking to; so does this one.

    The table that came with the question is already in session memory, so
    the answer to the question needs no re-attach once the address is given.
    """
    first = client.post(
        "/v1/chat",
        json=message("total revenue by region", csv_file(SALES), subject=None),
    ).json()
    parts = parts_by_type(first)
    assert set(parts) == {"text"}, "nothing is analysed before the person is known"
    assert "email address" in parts["text"][0]["text"]
    assert "I have sales.csv ready" in parts["text"][0]["text"]

    second = client.post(
        "/v1/chat",
        json=message(
            "it's Dana.Smith@Example.com -- total revenue by region",
            conversation_id=first["conversation_id"],
            subject=None,
        ),
    ).json()
    parts = parts_by_type(second)
    assert set(parts) == {"text", "image", "file"}, second["message"]["content"]
    text = parts["text"][0]["text"]
    assert text.startswith(
        "Thanks, dana.smith@example.com. Sum of revenue by region"
    ), text

    # And the conversation stays bound: a third turn is not asked again.
    third = client.post(
        "/v1/chat",
        json=message(
            "average units per product",
            conversation_id=first["conversation_id"],
            subject=None,
        ),
    ).json()
    assert "Average of units by product" in parts_by_type(third)["text"][0]["text"]


def test_a_client_that_asserts_the_subject_is_not_asked(client):
    reply = client.post(
        "/v1/chat", json=message("describe the data", csv_file(SALES))
    ).json()
    text = parts_by_type(reply)["text"][0]["text"]
    assert "email" not in text.lower()
    assert text.startswith("sales.csv: 5 rows, 5 columns.")


def test_a_returning_person_gets_their_last_table_back(client):
    """Long-term memory: a new conversation, the address, and the table is there."""
    who = "returning@example.com"
    client.post(
        "/v1/chat",
        json=message("total revenue by region", csv_file(SALES), subject=who),
    )

    back = client.post("/v1/chat", json=message(who, subject=None)).json()
    text = parts_by_type(back)["text"][0]["text"]
    assert text.startswith(
        "Welcome back, returning@example.com. Last time you analysed sales.csv "
        "(5 rows); I still have it."
    ), text

    reply = client.post(
        "/v1/chat",
        json=message(
            "max revenue by product",
            conversation_id=back["conversation_id"],
            subject=None,
        ),
    ).json()
    parts = parts_by_type(reply)
    assert set(parts) == {"text", "image", "file"}, "the remembered table was analysed"
    assert decoded_csv(parts["file"][0]) == [
        ["product", "revenue"],
        ["gadget", "700"],
        ["widget", "500"],
    ]


def test_remember_recall_and_forget_are_the_sdks_own_calls(client):
    who = "notes@example.com"

    def say(text: str) -> str:
        reply = client.post("/v1/chat", json=message(text, subject=who)).json()
        return parts_by_type(reply)["text"][0]["text"]

    assert (
        say("remember fiscal year: starts in April")
        == "Remembered fiscal_year: starts in April"
    )
    # Each call is a new conversation, under the same person.
    assert say("recall fiscal year") == "fiscal_year: starts in April"
    say("remember that the quarter closes on Friday")
    everything = say("what do you remember")
    assert "- fiscal_year: starts in April" in everything
    assert "- the_quarter_closes_on: the quarter closes on Friday" in everything
    assert say("forget fiscal year") == "Forgot fiscal_year."
    assert say("recall fiscal year") == "Nothing stored under 'fiscal_year'."

    # Another person sees none of it.
    other = client.post(
        "/v1/chat", json=message("what do you remember", subject="other@example.com")
    ).json()
    assert (
        parts_by_type(other)["text"][0]["text"] == "I have nothing stored for you yet."
    )


def test_search_finds_what_was_said_in_an_earlier_conversation(client):
    who = "searcher@example.com"
    client.post(
        "/v1/chat",
        json=message("remember the warehouse: moved to Malmo in March", subject=who),
    )
    found = client.post(
        "/v1/chat", json=message("search warehouse", subject=who)
    ).json()
    text = parts_by_type(found)["text"][0]["text"]
    assert text.startswith("From earlier conversations, about 'warehouse':"), text
    assert "Malmo" in text


def test_a_streamed_reply_carries_the_text_as_deltas_and_the_binary_parts_last(client):
    response = client.post(
        "/v1/chat/stream", json=message("total revenue by region", csv_file(SALES))
    )
    assert response.status_code == 200, response.text
    events = parse_sse(response.text)
    kinds = [event for event, _ in events]
    assert kinds[-1] == "message.completed"
    assert "tool_event" in kinds

    deltas = "".join(
        data["delta"]["text"] for event, data in events if event == "message.delta"
    )
    completed = next(data for event, data in events if event == "message.completed")
    parts = parts_by_type(completed)
    assert set(parts) == {"text", "image", "file"}
    assert deltas == parts["text"][0]["text"], (
        "joining the deltas must give exactly the completed reply's text"
    )
    # Nothing binary went out as a delta.
    assert all(
        set(data["delta"]) == {"text"}
        for event, data in events
        if event == "message.delta"
    )


# ── the agent decides what to remember and what to recall ─────────────────


def test_an_introduction_beats_the_subject_the_client_asserted(client):
    """The chat panel asserts the logged-in username; a person who says who
    they are has said it more precisely, and that is what memory is keyed by."""
    reply = client.post(
        "/v1/chat", json=message("Hi am dana@example.com", subject="gibson")
    ).json()
    text = parts_by_type(reply)["text"][0]["text"]
    assert text.startswith("Thanks, dana@example.com."), text
    # Reported to the client, which is how the panel's memory view follows it
    # and how the trace list shows a subject for the conversation.
    assert reply["metadata"]["subject"] == "dana@example.com"


def test_facts_said_in_passing_are_kept_and_answered_from(client):
    who = "dana.facts@example.com"
    first = client.post(
        "/v1/chat",
        json=message(f"Hi, I'm Dana ({who}), I work at Hopsworks", subject="gibson"),
    ).json()
    text = parts_by_type(first)["text"][0]["text"]
    assert text.startswith(
        "Thanks, Dana (dana.facts@example.com). Noted: name Dana, employer Hopsworks."
    ), text

    def ask(question: str, conversation_id: str | None = None) -> str:
        reply = client.post(
            "/v1/chat",
            json=message(question, conversation_id=conversation_id, subject="gibson"),
        ).json()
        return parts_by_type(reply)["text"][0]["text"]

    cid = first["conversation_id"]
    assert ask("where do I work?", cid) == "You work at Hopsworks."
    assert ask("who am I?", cid) == "You are Dana (dana.facts@example.com)."
    assert ask("my fiscal year is April", cid).startswith("Noted: fiscal year April. ")
    assert ask("what is my fiscal year?", cid) == "Your fiscal year is April."
    assert ask("where do I live?", cid) == "You haven't told me where you live yet."

    # A new conversation, the address alone: the facts came with the person.
    again = ask(f"{who} -- what do you know about me?")
    assert again.startswith("Thanks, Dana (dana.facts@example.com). You are Dana"), (
        again
    )
    assert "- employer: Hopsworks" in again
    assert "- fiscal year: April" in again


def test_a_name_given_before_the_address_is_kept_for_the_person(client):
    first = client.post(
        "/v1/chat", json=message("Hello, I'm Priya", subject=None)
    ).json()
    text = parts_by_type(first)["text"][0]["text"]
    assert text.startswith(
        "Nice to meet you, Priya. Before we start, what is your email"
    ), text

    second = client.post(
        "/v1/chat",
        json=message(
            "priya@example.com", conversation_id=first["conversation_id"], subject=None
        ),
    ).json()
    text = parts_by_type(second)["text"][0]["text"]
    assert text.startswith("Thanks, Priya (priya@example.com). Noted: name Priya."), (
        text
    )

    later = client.post(
        "/v1/chat", json=message("priya@example.com -- who am I?", subject=None)
    ).json()
    assert parts_by_type(later)["text"][0]["text"].endswith(
        "You are Priya (priya@example.com)."
    )


def test_an_introduction_and_a_question_in_one_message(client):
    reply = client.post(
        "/v1/chat",
        json=message(
            "Hi, I'm Sam (sam@example.com), I prefer line charts. Total revenue by region",
            csv_file(SALES),
            subject=None,
        ),
    ).json()
    parts = parts_by_type(reply)
    assert set(parts) == {"text", "image", "file"}, "the question was answered"
    text = parts["text"][0]["text"]
    assert text.startswith(
        "Thanks, Sam (sam@example.com). Noted: name Sam, preference line charts. Sum of revenue by region"
    ), text


def test_two_facts_in_one_clause_and_a_bare_introduction(client):
    who = "two.facts@example.com"
    first = client.post(
        "/v1/chat", json=message(f"Hi am {who}", subject="gibson")
    ).json()
    text = parts_by_type(first)["text"][0]["text"]
    assert text.startswith(f"Thanks, {who}. Attach a CSV"), (
        "a bare introduction is not a question"
    )

    second = client.post(
        "/v1/chat",
        json=message(
            "I'm Dana, I work at Hopsworks and I prefer line charts",
            conversation_id=first["conversation_id"],
            subject="gibson",
        ),
    ).json()
    text = parts_by_type(second)["text"][0]["text"]
    assert text.startswith(
        "Noted: name Dana, employer Hopsworks, preference line charts."
    ), text


# ── governed metrics: the semantic layer tools ────────────────────────────

METRICS_CSV = (
    "name,type,label,description,tags\n"
    "revenue,simple,Revenue,Paid order amounts,\n"
    "orders,simple,Order count,,\n"
    "revenue_per_order,ratio,Revenue per order,,\n"
)
DIMENSIONS_CSV = (
    "name,type,granularities,entity_path,description\n"
    "metric_time,time,DAY WEEK MONTH,,\n"
    "customer__country,categorical,,customer,\n"
)
REFUSAL = (
    "The query was refused: Unknown group-by. Call list_metrics for the metric "
    "names and get_dimensions for what those metrics can be grouped and filtered "
    "by, then ask again."
)


class FakeSemanticLayer:
    """The tools of `semantic_tools("plain", "sales")`, answering as the real ones do: CSV, or a sentence."""

    def __init__(self):
        self.calls: list[tuple[str, dict]] = []
        self.listing = METRICS_CSV
        self.query_answer: str | None = None
        self.dimensions = DIMENSIONS_CSV
        self.limits: list[int | None] = []
        self.sql_answer: str | None = None

    def tools(self) -> dict:
        return {
            name: getattr(self, name)
            for name in (
                "list_metrics",
                "get_dimensions",
                "query_metrics",
                "get_metrics_compiled_sql",
            )
        }

    def list_metrics(self):
        self.calls.append(("list_metrics", {}))
        return self.listing

    def get_dimensions(self, metrics):
        self.calls.append(("get_dimensions", {"metrics": metrics}))
        return self.dimensions

    def query_metrics(self, metrics, group_by=None, order_by=None, limit=None):
        self.calls.append(
            (
                "query_metrics",
                {"metrics": metrics, "group_by": group_by, "order_by": order_by},
            )
        )
        self.limits.append(limit)
        if self.query_answer is not None:
            return self.query_answer
        if metrics == ["revenue_per_order"]:
            return "revenue_per_order\n49.0\n"
        if group_by == ["customer__country"]:
            return "customer__country,revenue\nSE,190.75\nUS,125.75\nDE,75.5\n"
        if group_by == ["metric_time__month"]:
            return (
                "metric_time__month,revenue\n"
                "2026-01-01 00:00:00,150.25\n"
                "2026-02-01 00:00:00,186.0\n"
            )
        return "revenue\n392.0\n"

    def get_metrics_compiled_sql(self, metrics, group_by=None):
        self.calls.append(
            ("get_metrics_compiled_sql", {"metrics": metrics, "group_by": group_by})
        )
        if self.sql_answer is not None:
            return self.sql_answer
        return "SELECT SUM(amount) AS revenue FROM orders"

    def called(self, name: str) -> list[dict]:
        return [arguments for called, arguments in self.calls if called == name]


@pytest.fixture
def semantic_layer(example, monkeypatch):
    fake = FakeSemanticLayer()
    monkeypatch.setattr(example, "SEMANTIC_PROJECT", "sales")
    monkeypatch.setattr(example, "METRIC_TOOLS", fake.tools())
    return fake


def ask(client, text: str, *parts: dict) -> dict:
    response = client.post("/v1/chat", json=message(text, *parts))
    assert response.status_code == 200, response.text
    return response.json()


def test_without_a_semantic_project_a_metric_question_gets_the_help(client, example):
    assert example.METRIC_TOOLS == {}
    body = message("revenue by country", subject="no-metrics@example.com")
    response = client.post("/v1/chat", json=body)
    assert response.status_code == 200, response.text

    text = parts_by_type(response.json())["text"][0]["text"]
    assert "Attach a CSV" in text
    assert "semantic project" not in text


def test_a_metric_by_a_dimension_is_queried_and_charted(client, semantic_layer):
    parts = parts_by_type(ask(client, "revenue by country"))

    assert semantic_layer.called("query_metrics") == [
        {
            "metrics": ["revenue"],
            "group_by": ["customer__country"],
            "order_by": ["-revenue"],
        }
    ]
    text = parts["text"][0]["text"]
    assert text.startswith(
        "revenue by customer__country, from the sales semantic project: 3 groups."
    )
    assert "Highest: SE (190.75)" in text
    assert "Lowest: DE (75.5)" in text
    assert base64.b64decode(parts["image"][0]["data"])[:8] == b"\x89PNG\r\n\x1a\n"
    file = parts["file"][0]
    assert file["name"] == "revenue_by_customer_country.csv"
    assert decoded_csv(file) == [
        ["customer__country", "revenue"],
        ["SE", "190.75"],
        ["US", "125.75"],
        ["DE", "75.5"],
    ]


def test_a_metric_is_found_by_its_label_and_grouped_by_a_period(client, semantic_layer):
    parts = parts_by_type(ask(client, "Revenue per month"))

    assert semantic_layer.called("query_metrics")[0] == {
        "metrics": ["revenue"],
        "group_by": ["metric_time__month"],
        "order_by": ["metric_time__month"],
    }
    text = parts["text"][0]["text"]
    assert "| 2026-01-01 | 150.25 |" in text
    assert "| 2026-02-01 | 186 |" in text


def test_a_metric_alone_is_its_total(client, semantic_layer):
    parts = parts_by_type(ask(client, "what is the revenue?"))

    assert semantic_layer.called("query_metrics")[0]["group_by"] is None
    assert parts["text"][0]["text"] == "revenue, from the sales semantic project: 392."
    assert "image" not in parts


def test_the_metrics_are_listed(client, semantic_layer):
    parts = parts_by_type(ask(client, "what metrics are there?"))

    text = parts["text"][0]["text"]
    assert text.startswith("The sales semantic project serves 3 metrics:")
    assert "| revenue | Revenue | Paid order amounts |" in text
    assert parts["file"][0]["name"] == "metrics.csv"
    assert semantic_layer.called("query_metrics") == []


def test_how_a_metric_is_computed_is_its_compiled_sql(client, semantic_layer):
    text = parts_by_type(ask(client, "how is revenue by country computed?"))["text"][0][
        "text"
    ]

    assert semantic_layer.called("get_metrics_compiled_sql") == [
        {"metrics": ["revenue"], "group_by": ["customer__country"]}
    ]
    assert "SELECT SUM(amount) AS revenue FROM orders" in text
    assert semantic_layer.called("query_metrics") == []


def test_a_refused_query_is_said_as_the_tool_said_it(client, semantic_layer):
    semantic_layer.query_answer = REFUSAL

    parts = parts_by_type(ask(client, "revenue by country"))

    assert parts["text"][0]["text"] == REFUSAL
    assert "image" not in parts


def test_an_attached_table_is_analysed_as_a_table_not_as_a_metric(
    client, semantic_layer
):
    text = parts_by_type(ask(client, "total revenue by region", csv_file(SALES)))[
        "text"
    ][0]["text"]

    assert text.startswith("Sum of revenue by region, from 5 rows of sales.csv")
    assert semantic_layer.calls == []


def test_a_question_that_names_no_metric_falls_through_to_the_help(
    client, semantic_layer
):
    semantic_layer.listing = "This semantic project has no valid build yet."
    body = message("hello there", subject="nobody-with-a-table@example.com")
    response = client.post("/v1/chat", json=body)
    assert response.status_code == 200, response.text

    text = parts_by_type(response.json())["text"][0]["text"]
    assert "Attach a CSV" in text
    assert "sales semantic project" in text


def test_the_longest_metric_name_in_the_question_is_the_metric(client, semantic_layer):
    """`revenue` and `revenue_per_order` both start where the question says "revenue"."""
    parts = parts_by_type(ask(client, "What is revenue per order?"))

    assert semantic_layer.called("query_metrics") == [
        {
            "metrics": ["revenue_per_order"],
            "group_by": None,
            "order_by": ["-revenue_per_order"],
        }
    ]
    assert parts["text"][0]["text"] == (
        "revenue_per_order, from the sales semantic project: 49."
    )
    # "per order" is the metric's name, not a breakdown to look up
    assert semantic_layer.called("get_dimensions") == []


def test_a_breakdown_the_metric_does_not_have_is_said_not_dropped(
    client, semantic_layer
):
    parts = parts_by_type(ask(client, "revenue by department"))

    text = parts["text"][0]["text"]
    assert text.startswith("I cannot break revenue down by department.")
    assert "country" in text and "month" in text
    assert semantic_layer.called("query_metrics") == []


def test_dimensions_that_cannot_be_read_are_said_not_taken_for_a_total(
    client, semantic_layer
):
    semantic_layer.dimensions = "The semantic layer could not answer: timed out."

    parts = parts_by_type(ask(client, "revenue by country"))

    assert parts["text"][0]["text"] == semantic_layer.dimensions
    assert semantic_layer.called("query_metrics") == []


def test_a_metric_query_asks_for_one_row_more_than_it_shows(
    client, semantic_layer, example
):
    ask(client, "revenue by country")

    assert semantic_layer.limits == [example.METRIC_ROW_LIMIT + 1]
    assert example.METRIC_ROW_LIMIT > 100


def test_a_row_past_the_limit_proves_there_are_more_groups(
    client, semantic_layer, example, monkeypatch
):
    monkeypatch.setattr(example, "METRIC_ROW_LIMIT", 2)

    parts = parts_by_type(ask(client, "revenue by country"))

    text = parts["text"][0]["text"]
    assert "the first 2 groups, highest by revenue; there are more" in text
    assert "Highest: SE (190.75)" in text
    assert "Lowest" not in text.split("\n")[0]
    assert len(decoded_csv(parts["file"][0])) == 3


def test_exactly_as_many_groups_as_the_limit_is_every_group(
    client, semantic_layer, example, monkeypatch
):
    monkeypatch.setattr(example, "METRIC_ROW_LIMIT", 3)

    text = parts_by_type(ask(client, "revenue by country"))["text"][0]["text"]

    assert "3 groups." in text
    assert "Lowest: DE (75.5)" in text
    assert "more" not in text.split("\n")[0]


STALE = (
    "Note: the newest definitions of this semantic project have not compiled, "
    "so an older build answered."
)
AT_LIMIT = (
    "Note: the result reached the semantic layer's row limit, so there may be more "
    "rows than these. Narrow the query with filters, fewer group-bys or a limit "
    "before drawing a conclusion from it."
)


def test_a_note_after_the_rows_is_a_caveat_not_a_row(client, semantic_layer):
    semantic_layer.query_answer = (
        "customer__country,revenue\nSE,190.75\nDE,75.5\n\n" + STALE + "\n"
    )

    parts = parts_by_type(ask(client, "revenue by country"))

    text = parts["text"][0]["text"]
    assert "2 groups." in text
    assert "Lowest: DE (75.5)" in text
    assert text.endswith(STALE)
    assert decoded_csv(parts["file"][0]) == [
        ["customer__country", "revenue"],
        ["SE", "190.75"],
        ["DE", "75.5"],
    ]


def test_a_group_whose_name_starts_like_a_note_is_a_group(client, semantic_layer):
    semantic_layer.query_answer = (
        "customer__country,revenue\nSE,190.75\nNote: unknown,75.5\n"
    )

    text = parts_by_type(ask(client, "revenue by country"))["text"][0]["text"]

    assert "2 groups." in text
    assert "Lowest: Note: unknown (75.5)" in text


def test_the_semantic_layers_own_limit_says_there_may_be_more(client, semantic_layer):
    semantic_layer.query_answer = (
        "customer__country,revenue\nSE,190.75\nDE,75.5\n\n" + AT_LIMIT + "\n"
    )

    text = parts_by_type(ask(client, "revenue by country"))["text"][0]["text"]

    head = text.split("\n")[0]
    assert "2 groups." in head and "Lowest: DE (75.5)" in head
    assert "There may be more groups than these" in head
    assert "there are more" not in head


def test_a_group_with_no_value_is_not_ranked_and_numbers_rank_as_numbers(
    client, semantic_layer
):
    semantic_layer.query_answer = "customer__country,revenue\nSE,100\nDE,9\nUS,\n"

    parts = parts_by_type(ask(client, "revenue by country"))

    head = parts["text"][0]["text"].split("\n")[0]
    assert "3 groups." in head
    assert "Highest: SE (100)" in head
    assert "Lowest: DE (9)" in head
    assert "1 group has no value." in head
    assert ["US", ""] in decoded_csv(parts["file"][0])


def test_no_group_with_a_value_is_said(client, semantic_layer):
    semantic_layer.query_answer = "customer__country,revenue\nSE,\nDE,\n"

    parts = parts_by_type(ask(client, "revenue by country"))

    assert "none of the 2 groups has a value" in parts["text"][0]["text"]
    assert "image" not in parts


def test_an_answer_cut_before_its_first_row_is_not_an_empty_result(
    client, semantic_layer
):
    semantic_layer.query_answer = (
        "customer__country,revenue\n\n"
        "Note: the answer was cut at 50000 characters, so rows are missing. "
        "Ask for fewer rows with a limit, filters or fewer group-bys.\n"
    )

    text = parts_by_type(ask(client, "revenue by country"))["text"][0]["text"]

    assert text.startswith("The answer for revenue was too large to read.")
    assert "no rows" not in text
    assert "was cut at 50000 characters" in text


def test_the_dimension_of_the_entity_asked_for_is_the_group_by(client, semantic_layer):
    """`supplier__country` comes first; the question says whose country."""
    semantic_layer.dimensions = (
        "name,type,grains,entity_path\n"
        "supplier__country,categorical,,supplier\n"
        "customer__country,categorical,,customer\n"
    )

    ask(client, "revenue by customer country")

    assert semantic_layer.called("query_metrics")[0]["group_by"] == [
        "customer__country"
    ]


def test_a_breakdown_two_dimensions_could_mean_is_asked_back(client, semantic_layer):
    semantic_layer.dimensions = (
        "name,type,grains,entity_path\n"
        "supplier__country,categorical,,supplier\n"
        "customer__country,categorical,,customer\n"
    )

    text = parts_by_type(ask(client, "revenue by country"))["text"][0]["text"]

    assert "supplier country, customer country" in text
    assert text.endswith("Which one?")
    assert semantic_layer.called("query_metrics") == []


def test_a_dimension_named_for_a_period_is_not_the_calendar(client, semantic_layer):
    semantic_layer.dimensions = (
        "name,type,granularities,entity_path,description\n"
        "metric_time,time,DAY WEEK MONTH YEAR,,\n"
        "customer__fiscal_year,categorical,,customer,\n"
    )
    semantic_layer.query_answer = "customer__fiscal_year,revenue\nFY25,10\nFY26,20\n"

    ask(client, "revenue by customer fiscal year")
    ask(client, "revenue by fiscal year")

    assert [call["group_by"] for call in semantic_layer.called("query_metrics")] == [
        ["customer__fiscal_year"],
        ["customer__fiscal_year"],
    ]


def test_a_bare_period_is_the_calendar(client, semantic_layer):
    semantic_layer.dimensions = (
        "name,type,granularities,entity_path,description\n"
        "metric_time,time,DAY WEEK MONTH YEAR,,\n"
        "customer__fiscal_year,categorical,,customer,\n"
    )
    semantic_layer.query_answer = "metric_time__year,revenue\n2026-01-01 00:00:00,30\n"

    ask(client, "revenue by year")

    assert semantic_layer.called("query_metrics")[0]["group_by"] == [
        "metric_time__year"
    ]


def test_a_dimension_called_year_and_the_calendar_year_are_asked_back(
    client, semantic_layer
):
    semantic_layer.dimensions = (
        "name,type,granularities,entity_path,description\n"
        "metric_time,time,DAY WEEK MONTH YEAR,,\n"
        "order__year,categorical,,order,\n"
    )

    text = parts_by_type(ask(client, "revenue by year"))["text"][0]["text"]

    assert "order year, metric time year" in text and text.endswith("Which one?")
    assert semantic_layer.called("query_metrics") == []


def test_group_identifiers_stay_the_text_they_are(client, semantic_layer):
    semantic_layer.query_answer = "customer__country,revenue\n001,100\n01,9\n"

    parts = parts_by_type(ask(client, "revenue by country"))

    head = parts["text"][0]["text"].split("\n")[0]
    assert "Highest: 001 (100)" in head and "Lowest: 01 (9)" in head
    assert decoded_csv(parts["file"][0]) == [
        ["customer__country", "revenue"],
        ["001", "100"],
        ["01", "9"],
    ]


def test_integers_past_what_a_float_holds_rank_and_read_exactly(client, semantic_layer):
    semantic_layer.query_answer = (
        "metric_time__month,revenue\n"
        "2026-01-01 00:00:00,9007199254740992\n"
        "2026-02-01 00:00:00,9007199254740993\n"
        "2026-03-01 00:00:00,\n"
    )

    parts = parts_by_type(ask(client, "revenue by month"))

    head = parts["text"][0]["text"].split("\n")[0]
    assert "Highest: 2026-02-01 (9007199254740993)" in head
    assert "Lowest: 2026-01-01 (9007199254740992)" in head
    assert "1 group has no value." in head
    assert ["2026-02-01 00:00:00", "9007199254740993"] in decoded_csv(parts["file"][0])


def test_a_capped_time_series_qualifies_both_extremes(client, semantic_layer):
    semantic_layer.query_answer = (
        "metric_time__month,revenue\n"
        "2026-01-01 00:00:00,150.25\n"
        "2026-02-01 00:00:00,186.0\n\n" + AT_LIMIT + "\n"
    )

    text = parts_by_type(ask(client, "revenue by month"))["text"][0]["text"]

    head = text.split("\n")[0]
    assert "2 periods returned, and there may be more." in head
    assert (
        "Among these, highest: 2026-02-01 (186); lowest: 2026-01-01 (150.25)." in head
    )
    assert "Highest:" not in head


CUT = (
    "Note: the answer was cut at 50000 characters, so rows are missing. "
    "Ask for fewer rows with a limit, filters or fewer group-bys."
)


def test_a_metric_list_that_was_cut_is_not_presented_as_the_catalog(
    client, semantic_layer
):
    semantic_layer.listing = (
        "name,type,label,description,tags\nrevenue,simple,Revenue,,\n\n" + CUT + "\n"
    )

    text = parts_by_type(ask(client, "which metrics are there?"))["text"][0]["text"]

    assert text.startswith(
        "The first 1 metric of the sales semantic project; the list was cut"
    )
    assert "serves 1 metric" not in text
    assert text.endswith(CUT)


def test_a_breakdown_missing_from_a_cut_dimension_list_is_not_called_unavailable(
    client, semantic_layer
):
    semantic_layer.dimensions = DIMENSIONS_CSV + "\n" + CUT + "\n"

    text = parts_by_type(ask(client, "revenue by department"))["text"][0]["text"]

    assert text.startswith("I could not find department among the first 2 dimensions")
    assert "I cannot break" not in text
    assert CUT in text
    assert semantic_layer.called("query_metrics") == []


def test_a_longer_name_may_be_past_the_cut_of_the_metric_list(client, semantic_layer):
    """`revenue` is in the part returned; `net_revenue` may be in the part that was not."""
    semantic_layer.listing = (
        "name,type,label,description,tags\nrevenue,simple,Revenue,,\n\n" + CUT + "\n"
    )

    text = parts_by_type(ask(client, "what is net revenue?"))["text"][0]["text"]

    assert text.startswith(
        "The question may name revenue, or a metric with a longer name"
    )
    assert "exact name" in text and CUT in text
    assert semantic_layer.called("query_metrics") == []


def test_a_metric_named_alone_is_answered_from_a_cut_list(client, semantic_layer):
    semantic_layer.listing = (
        "name,type,label,description,tags\nrevenue,simple,Revenue,,\n\n" + CUT + "\n"
    )

    text = parts_by_type(ask(client, "what is revenue?"))["text"][0]["text"]

    assert text.startswith("revenue, from the sales semantic project: 392.")


def test_the_end_of_a_name_is_not_enough_in_a_cut_dimension_list(
    client, semantic_layer
):
    """`supplier__country` is in the part returned; the question says customer."""
    semantic_layer.dimensions = (
        "name,type,granularities,entity_path,description\n"
        "supplier__country,categorical,,supplier,\n\n" + CUT + "\n"
    )

    text = parts_by_type(ask(client, "revenue by customer country"))["text"][0]["text"]

    assert text.startswith(
        "I found supplier country for customer country, but the list"
    )
    assert "whole name" in text and CUT in text
    assert semantic_layer.called("query_metrics") == []


def test_a_whole_dimension_name_is_enough_in_a_cut_dimension_list(
    client, semantic_layer
):
    semantic_layer.dimensions = (
        "name,type,granularities,entity_path,description\n"
        "customer__country,categorical,,customer,\n\n" + CUT + "\n"
    )

    ask(client, "revenue by customer country")

    assert semantic_layer.called("query_metrics")[0]["group_by"] == [
        "customer__country"
    ]


def test_a_wide_decimal_is_shown_whole(client, semantic_layer):
    """A DECIMAL(38, 2) has more digits than the default decimal context holds."""
    semantic_layer.query_answer = "revenue\n123456789012345678901234567890.12\n"

    text = parts_by_type(ask(client, "total revenue"))["text"][0]["text"]

    assert text == (
        "revenue, from the sales semantic project: 123456789012345678901234567890.12."
    )


TIME_DIMENSIONS = (
    "name,type,granularities,entity_path,description\n"
    "metric_time,time,day week month,,\n"
    "order__order_ts,time,day week month,order,\n"
)


def test_a_named_time_dimension_keeps_the_grain_asked_for(client, semantic_layer):
    semantic_layer.dimensions = TIME_DIMENSIONS
    semantic_layer.query_answer = "order__order_ts__week,revenue\n2026-01-05 00:00:00,10\n2026-01-12 00:00:00,20\n"

    ask(client, "revenue by order__order_ts__week")
    ask(client, "revenue by order order ts")

    assert [call["group_by"] for call in semantic_layer.called("query_metrics")] == [
        ["order__order_ts__week"],
        ["order__order_ts"],
    ]


def test_a_grain_a_time_dimension_does_not_have_is_said(client, semantic_layer):
    semantic_layer.dimensions = TIME_DIMENSIONS

    text = parts_by_type(ask(client, "revenue by order__order_ts__quarter"))["text"][0][
        "text"
    ]

    assert text == (
        "order__order_ts is not available by quarter. It is available by: day, week, month."
    )
    assert semantic_layer.called("query_metrics") == []


def test_a_metric_typed_out_is_not_matched_by_a_part_of_it(client, semantic_layer):
    """`total_revenue` is past the cut; the `revenue` inside it is not what was asked for."""
    semantic_layer.listing = (
        "name,type,label,description,tags\nrevenue,simple,Revenue,,\n\n" + CUT + "\n"
    )

    text = parts_by_type(ask(client, "what is total_revenue?"))["text"][0]["text"]

    assert text.startswith("total_revenue is not among the first 1 metrics")
    assert CUT in text
    assert semantic_layer.called("query_metrics") == []


def test_words_that_may_be_a_longer_name_are_asked_back_in_a_cut_list(
    client, semantic_layer
):
    semantic_layer.listing = (
        "name,type,label,description,tags\nrevenue,simple,Revenue,,\n\n" + CUT + "\n"
    )
    semantic_layer.dimensions = (
        "name,type,granularities,entity_path,description\norder,categorical,,,\n"
    )

    for question in ("what is revenue per order?", "what is total revenue?"):
        text = parts_by_type(ask(client, question))["text"][0]["text"]
        assert text.startswith(
            "The question may name revenue, or a metric with a longer name"
        )

    assert semantic_layer.called("query_metrics") == []
    assert semantic_layer.called("get_dimensions") == []


def test_a_metric_typed_out_that_the_whole_list_lacks_is_not_another_metric(
    client, semantic_layer
):
    ask(client, "what is total_revenue?")

    assert semantic_layer.called("query_metrics") == []


def test_a_dimension_past_the_cut_is_not_the_calendar(client, semantic_layer):
    """`customer__fiscal_year` is past the cut; "year" alone would be the calendar's."""
    semantic_layer.dimensions = (
        "name,type,granularities,entity_path,description\n"
        "metric_time,time,day week month year,,\n\n" + CUT + "\n"
    )

    text = parts_by_type(ask(client, "revenue by customer fiscal year"))["text"][0][
        "text"
    ]

    assert text.startswith(
        "I could not find customer fiscal year among the first 1 dim"
    )
    assert semantic_layer.called("query_metrics") == []


def test_the_calendar_is_meant_only_when_nothing_else_is_named(client, semantic_layer):
    semantic_layer.dimensions = (
        "name,type,granularities,entity_path,description\n"
        "metric_time,time,day week month year,,\n"
    )
    semantic_layer.query_answer = "metric_time__year,revenue\n2026-01-01 00:00:00,30\n"

    refused = parts_by_type(ask(client, "revenue by customer fiscal year"))["text"][0][
        "text"
    ]
    ask(client, "revenue by year")
    ask(client, "revenue by metric_time__year")
    ask(client, "revenue by calendar year")

    assert refused.startswith("I cannot break revenue down by customer fiscal year.")
    assert [call["group_by"] for call in semantic_layer.called("query_metrics")] == [
        ["metric_time__year"]
    ] * 3


HOURLY_DIMENSIONS = (
    "name,type,granularities,entity_path,description\n"
    "metric_time,time,day week month,,\n"
    "order__order_ts,time,minute hour day week,order,\n"
)


@pytest.mark.parametrize(
    ("asked", "group_by"),
    [
        ("order__order_ts__hour", "order__order_ts__hour"),
        ("order_ts per week", "order__order_ts__week"),
        ("order ts by hour", "order__order_ts__hour"),
        # the month of the year, not a bucket per month: passed on as typed
        ("order__order_ts__extract_month", "order__order_ts__extract_month"),
        ("order__order_ts", "order__order_ts"),
    ],
)
def test_what_is_asked_of_a_named_time_dimension_is_what_is_queried(
    client, semantic_layer, asked, group_by
):
    semantic_layer.dimensions = HOURLY_DIMENSIONS
    semantic_layer.query_answer = f"{group_by},revenue\n2026-01-05 10:00:00,10\n"

    ask(client, f"revenue by {asked}")

    assert semantic_layer.called("query_metrics")[0]["group_by"] == [group_by]


def test_words_about_a_time_dimension_that_are_not_a_grain_are_not_guessed(
    client, semantic_layer
):
    semantic_layer.dimensions = HOURLY_DIMENSIONS

    text = parts_by_type(ask(client, "revenue by order order ts extract month"))[
        "text"
    ][0]["text"]

    assert text.startswith(
        'I cannot tell what "extract month" asks of order__order_ts.'
    )
    assert "order__order_ts__extract_month" in text
    assert semantic_layer.called("query_metrics") == []


def test_a_typed_group_by_that_names_no_dimension_resolves_to_none(
    client, semantic_layer
):
    semantic_layer.dimensions = (
        "name,type,granularities,entity_path,description\n"
        "supplier__country,categorical,,supplier,\n"
    )

    text = parts_by_type(ask(client, "revenue by customer__country"))["text"][0]["text"]

    assert text.startswith("I cannot break revenue down by customer country.")
    assert semantic_layer.called("query_metrics") == []


TWO_NET_REVENUES = [
    "adjusted_revenue_usd,simple,Net Revenue,,",
    "net_revenue,simple,Net revenue in local currency,,",
]


@pytest.mark.parametrize("rows", [TWO_NET_REVENUES, TWO_NET_REVENUES[::-1]])
def test_a_metric_typed_by_its_name_is_not_the_one_labelled_so(
    client, semantic_layer, rows
):
    semantic_layer.listing = (
        "name,type,label,description,tags\n" + "\n".join(rows) + "\n"
    )
    semantic_layer.query_answer = "net_revenue\n100\n"

    ask(client, "what is net_revenue?")

    assert [call["metrics"] for call in semantic_layer.called("query_metrics")] == [
        ["net_revenue"]
    ]


def test_a_metric_typed_by_a_name_past_the_cut_is_not_the_one_labelled_so(
    client, semantic_layer
):
    semantic_layer.listing = (
        "name,type,label,description,tags\n" + TWO_NET_REVENUES[0] + "\n\n" + CUT + "\n"
    )

    text = parts_by_type(ask(client, "what is net_revenue?"))["text"][0]["text"]

    assert text.startswith("net_revenue is not among the first 1 metrics")
    assert semantic_layer.called("query_metrics") == []


def test_a_typed_time_dimension_takes_the_grain_beside_it(client, semantic_layer):
    semantic_layer.dimensions = HOURLY_DIMENSIONS
    semantic_layer.query_answer = "order__order_ts__week,revenue\n2026-01-05,10\n"

    ask(client, "revenue by order__order_ts per week")

    assert semantic_layer.called("query_metrics")[0]["group_by"] == [
        "order__order_ts__week"
    ]


def test_words_beside_a_whole_typed_group_by_are_not_dropped(client, semantic_layer):
    semantic_layer.dimensions = HOURLY_DIMENSIONS

    text = parts_by_type(ask(client, "revenue by order__order_ts__hour per week"))[
        "text"
    ][0]["text"]

    assert text.startswith('I cannot tell what "week" adds to order__order_ts__hour.')
    assert semantic_layer.called("query_metrics") == []


@pytest.mark.parametrize(
    "asked",
    ["customer__country and order__order_ts", "customer country and order order ts"],
)
def test_two_dimensions_are_asked_back_not_answered_with_the_first(
    client, semantic_layer, asked
):
    semantic_layer.dimensions = (
        "name,type,granularities,entity_path,description\n"
        "customer__country,categorical,,customer,\n"
        "order__order_ts,time,day week,order,\n"
    )

    text = parts_by_type(ask(client, f"revenue by {asked}"))["text"][0]["text"]

    assert text.startswith("I can break a metric down by one dimension at a time")
    assert "customer__country" in text and "order__order_ts" in text
    assert semantic_layer.called("query_metrics") == []


HOURLY_METRIC_TIME = "name,type,granularities,entity_path,description\nmetric_time,time,hour day week,,\n"


def test_two_hours_of_one_day_stay_two_hours(client, semantic_layer):
    semantic_layer.dimensions = HOURLY_METRIC_TIME
    semantic_layer.query_answer = (
        "metric_time__hour,revenue\n2026-01-05 09:00:00,15\n2026-01-05 10:00:00,37\n"
    )

    parts = parts_by_type(ask(client, "revenue by metric_time__hour"))
    text = parts["text"][0]["text"]

    assert "Highest: 2026-01-05 10:00 (37)" in text
    assert "Lowest: 2026-01-05 09:00 (15)" in text
    assert "| 2026-01-05 09:00 | 15 |" in text
    exported = base64.b64decode(parts["file"][0]["data"]).decode()
    assert exported.splitlines() == [
        "metric_time__hour,revenue",
        "2026-01-05 09:00:00,15",
        "2026-01-05 10:00:00,37",
    ]


def test_an_hourly_period_at_midnight_keeps_its_hour(client, semantic_layer):
    semantic_layer.dimensions = HOURLY_METRIC_TIME
    semantic_layer.query_answer = "metric_time__hour,revenue\n2026-01-05 00:00:00,15\n"

    text = parts_by_type(ask(client, "revenue by metric_time__hour"))["text"][0]["text"]

    assert "| 2026-01-05 00:00 | 15 |" in text


@pytest.mark.parametrize(
    "question",
    [
        "what is revenue for completed orders?",
        "what is revenue where order__status = 'completed'?",
        "revenue in 2025",
        "revenue and orders",
    ],
)
def test_a_condition_the_answer_would_not_apply_is_said_not_dropped(
    client, semantic_layer, question
):
    text = parts_by_type(ask(client, question))["text"][0]["text"]

    assert text.startswith("I can give revenue as a whole or broken down by one dim")
    assert "would be a different number" in text
    assert semantic_layer.called("query_metrics") == []


def test_the_condition_is_quoted_back(client, semantic_layer):
    text = parts_by_type(ask(client, "what is revenue for completed orders?"))["text"][
        0
    ]["text"]

    assert '"for completed orders"' in text


@pytest.mark.parametrize(
    "question",
    ["what is revenue?", "show me the total revenue", "revenue", "What's our revenue?"],
)
def test_a_metric_asked_for_plainly_is_still_answered(client, semantic_layer, question):
    semantic_layer.query_answer = "revenue\n392\n"

    text = parts_by_type(ask(client, question))["text"][0]["text"]

    assert "392" in text
    assert semantic_layer.called("query_metrics")[0]["metrics"] == ["revenue"]


LONGER_LABEL = [
    "net_revenue,simple,Net revenue in local currency,,",
    "monthly_recognized_revenue,simple,Net Revenue by Month,,",
]


@pytest.mark.parametrize("rows", [LONGER_LABEL, LONGER_LABEL[::-1]])
@pytest.mark.parametrize("typed", ["`net_revenue`", "net_revenue"])
def test_a_longer_label_does_not_take_a_typed_name_and_its_breakdown(
    client, semantic_layer, rows, typed
):
    semantic_layer.listing = (
        "name,type,label,description,tags\n" + "\n".join(rows) + "\n"
    )
    semantic_layer.dimensions = (
        "name,type,granularities,entity_path,description\n"
        "metric_time,time,day week month,,\n"
    )
    semantic_layer.query_answer = "metric_time__month,net_revenue\n2026-01-01,100\n"

    ask(client, f"show {typed} by month")

    queried = semantic_layer.called("query_metrics")
    assert [(call["metrics"], call["group_by"]) for call in queried] == [
        (["net_revenue"], ["metric_time__month"])
    ]


def test_a_single_word_name_in_backticks_is_taken_before_a_longer_label(
    client, semantic_layer
):
    semantic_layer.listing = (
        "name,type,label,description,tags\n"
        "monthly_revenue,simple,Revenue by Month,,\n"
        "revenue,simple,Revenue,,\n"
    )
    semantic_layer.dimensions = (
        "name,type,granularities,entity_path,description\n"
        "metric_time,time,day week month,,\n"
    )
    semantic_layer.query_answer = "metric_time__month,revenue\n2026-01-01,100\n"

    ask(client, "show `revenue` by month")

    queried = semantic_layer.called("query_metrics")
    assert [(call["metrics"], call["group_by"]) for call in queried] == [
        (["revenue"], ["metric_time__month"])
    ]


def test_a_refused_compilation_is_not_shown_as_sql(client, semantic_layer):
    refusal = "The semantic project sales has no valid build yet. Validate it, then ask again."
    semantic_layer.sql_answer = refusal

    text = parts_by_type(ask(client, "how is revenue computed?"))["text"][0]["text"]

    assert text.endswith(refusal)
    assert "```" not in text
    assert "is computed by this query" not in text


@pytest.mark.parametrize(
    ("value", "shown"),
    [
        ("0.003", "0.003"),
        ("-0.0043", "-0.0043"),
        ("0.125", "0.13"),
        ("0.00012345", "0.00012"),
        ("0.5", "0.5"),
        ("0.996", "1"),
        ("12.345", "12.35"),
        ("392.0", "392"),
        ("0", "0"),
    ],
)
def test_a_small_rate_is_not_rounded_to_nothing(client, semantic_layer, value, shown):
    semantic_layer.query_answer = f"revenue\n{value}\n"

    text = parts_by_type(ask(client, "what is revenue?"))["text"][0]["text"]

    assert text.splitlines()[0].endswith(f": {shown}.")


def test_small_rates_keep_their_digits_in_the_breakdown(client, semantic_layer):
    semantic_layer.query_answer = "customer__country,revenue\nSE,0.0043\nDE,0.003\n"

    text = parts_by_type(ask(client, "revenue by country"))["text"][0]["text"]

    assert "Highest: SE (0.0043)" in text
    assert "Lowest: DE (0.003)" in text
    assert "| DE | 0.003 |" in text
