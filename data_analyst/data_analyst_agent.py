"""A data analyst agent: a CSV in, a chart and the numbers out.

Multimodal both ways, and no model in it. The user attaches a table and asks
an aggregate question -- "total revenue by region", "average price per
category", "describe the data" -- and the agent answers with three parts:
a text summary, a PNG chart and a CSV of the aggregated rows. Every part is
computed from the data, so the reply is the same for the same question, which
is what makes it gradable with `contains` and `regex` checks and usable as a
template: swap `_answer` for a model-backed analysis and the plumbing stays.

What the example shows of the protocol:

- `input_modalities` / `output_modalities` in the manifest, which is what
  makes the chat panel offer an attachment picker and render the reply's
  image inline and its file as a download.
- A file arriving two ways. A client posting to `/v1/chat` sends it as a
  `file` part (base64). The Hopsworks chat panel inlines text files into the
  message instead, as `--- Attached file: <name> --- ... --- End of <name> ---`
  blocks, so an agent that wants a CSV from the panel reads both.
- `AgentResponse.parts(...)` mixing text, image and file, from a `@stream`
  handler: the text goes out as deltas, the binary parts travel only in the
  completed reply, and the completed reply carries the whole text again.
- Progress events (`ctx.emit_event`) around each step, which the panel shows
  as chips and the trace records on the turn.

Governed metrics, when the deployment names a semantic project
(`DATA_ANALYST_SEMANTIC_PROJECT`):

- A question that names a metric of that semantic project -- "revenue by
  country", "orders by month", "how is revenue computed" -- is answered from
  the semantic layer with the tools of `semantic_tools`, the same ones a
  model-backed agent puts in its tool list: `list_metrics` to know the
  metrics, `get_dimensions` for what they can be grouped by, `query_metrics`
  for the rows and `get_metrics_compiled_sql` for the SQL behind them. The
  definitions hold the joins and the aggregations, so nothing here writes
  SQL, and the reply is the same three parts as for an attached table.
- The rules below stand in for the model: they pick the metric and the
  group-by out of the question and call the tool. Hand the same tools to a
  model, `semantic_tools("langgraph", SEMANTIC_PROJECT)`, and it does the
  picking.
- A table attached to the message is still analysed as a table: the file the
  person brought wins over the metric of the same name.

Memory, in three tiers, with no model driving any of it:

- Working memory is the conversation, kept by `ManagedMemoryService` in the
  project database; the chat panel's Memory tab shows it. The table attached
  to a conversation is kept beside it in session scope (`ctx.remember(...,
  scope="session")`), so a follow-up question needs no re-attach and a
  restart or a second replica sees the same table.
- Short-term memory is a rolling summary of older turns, folded by a rule
  (`fold`) that keeps the questions and drops the inlined attachments, which
  would otherwise sit in the transcript at full length.
- Long-term memory is keyed by the person. An introduction in the
  conversation -- "Hi, I'm Dana, dana@example.com" -- is what identifies them:
  the address becomes the subject (`ctx.rebind_subject`), even when the
  client asserted one, as the Hopsworks chat panel does with the logged-in
  username. A conversation that never says who it is with is asked once, as
  the other examples ask. A client with a login that asserts a real subject
  is never asked.
- What goes into memory and what comes back out is the agent's decision,
  not the user's. Statements about the person -- a name, where they work,
  where they live, what they prefer, "my fiscal year is April" -- are kept
  as facts under the person (`ctx.remember`) as they are said; the table
  attached and the question asked are kept as the last table. On a later
  turn they are read back without being asked for: the greeting uses the
  name, the last table is there to analyse, and a question about the person
  ("where do I work?", "what's my fiscal year?", "what do you know about
  me?") is answered from the facts (`ctx.state`, `ctx.recall`). "Forget my
  employer" / "forget everything" erase (`ctx.forget`), and "search
  <words>" looks through earlier conversations (`memory.search`). The
  explicit `remember <key>: <value>` / `recall <key>` forms still work, for
  a fact the rules would not pick up.
"""

from __future__ import annotations

import asyncio
import base64
import io
import json
import os
import re
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation, localcontext

import matplotlib


matplotlib.use("Agg")  # headless: there is no display in a serving pod

import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from hopsworks_agents.protocol import (  # noqa: E402
    AgentApp,
    AgentError,
    AgentResponse,
    FileContent,
    ImageContent,
    ManagedMemoryService,
    TextContent,
)


try:  # an agent image built before the SDK had the semantic layer tools
    from hopsworks_agents.protocol import semantic_tools  # noqa: E402
    from hopsworks_agents.protocol.semantic import split_notes  # noqa: E402
except ImportError:  # pragma: no cover - depends on the image
    semantic_tools = None
    split_notes = None


#: How the Hopsworks chat panel inlines a text attachment into the message.
ATTACHED_FILE = re.compile(
    r"--- Attached file: (?P<name>[^\n]+?) ---\n(?P<body>.*?)\n--- End of (?P=name) ---",
    re.DOTALL,
)
TABLE_SUFFIXES = (".csv", ".tsv", ".txt")
TABLE_MEDIA_TYPES = ("text/csv", "text/tab-separated-values", "text/plain")

#: Words in a question that pick the aggregate. Checked in this order; "sum"
#: when none is present.
AGGREGATES: list[tuple[str, tuple[str, ...]]] = [
    ("mean", ("average", "mean", "avg")),
    ("median", ("median",)),
    ("count", ("count", "how many", "number of")),
    ("max", ("max", "maximum", "highest", "largest", "biggest")),
    ("min", ("min", "minimum", "lowest", "smallest")),
    ("sum", ("sum", "total")),
]
AGGREGATE_LABELS = {
    "sum": "Sum",
    "mean": "Average",
    "median": "Median",
    "count": "Count",
    "max": "Maximum",
    "min": "Minimum",
}
DESCRIBE_WORDS = ("describe", "summar", "what is in", "what's in", "columns", "schema")
#: "by month" on a table with a date column groups by that period of the date.
PERIODS = {"day": "D", "week": "W", "month": "M", "quarter": "Q", "year": "Y"}
MAX_GROUPS_IN_CHART = 20
MAX_GROUPS_IN_TEXT = 10

HELP = (
    "Attach a CSV and ask me about it. I answer aggregate questions -- "
    "'total revenue by region', 'average price per category', 'how many orders "
    "by month' -- with a summary, a chart and the numbers as a CSV. "
    "'Describe the data' lists the columns."
)
ASK_EMAIL = (
    "Before we start, what is your email address? It is how I keep what you "
    "analysed for next time."
)
MEMORY_HELP = (
    "Tell me about yourself as we go -- your name, where you work, what you "
    "prefer -- and I keep it for next time without being asked; ask me what I "
    "know about you whenever you like."
)
#: The semantic project whose metrics this deployment answers from, if any.
SEMANTIC_PROJECT = os.environ.get("DATA_ANALYST_SEMANTIC_PROJECT", "").strip()
#: The semantic layer tools as bare functions, bound to that semantic project
#: so no call names it. A model-backed agent registers the same tools in its
#: framework's type: `semantic_tools("langgraph", SEMANTIC_PROJECT)`.
METRIC_TOOLS = (
    {tool.__name__: tool for tool in semantic_tools("plain", SEMANTIC_PROJECT)}
    if SEMANTIC_PROJECT and semantic_tools is not None
    else {}
)
METRICS_HELP = (
    "I also answer from the metrics of the {project} semantic project: ask "
    "'what metrics are there', '<metric> by <dimension>', '<metric> by month' "
    "or 'how is <metric> computed'."
)
LIST_METRICS_WORDS = (
    "what metrics",
    "which metrics",
    "list metrics",
    "list the metrics",
    "show metrics",
    "show the metrics",
    "available metrics",
)
SQL_WORDS = ("sql", "how is", "how are", "computed", "calculated", "defined")
#: How many rows a metric query asks for. More groups than this and the
#: summary says it describes only the rows it was given.
METRIC_ROW_LIMIT = 1000
#: Whole-sentence statements about the person, kept as facts without being
#: told to. The key names what the fact is, as the memory tab shows it.
INTRODUCTIONS: list[tuple[str, re.Pattern[str]]] = [
    # the lead-in in any case, the name capitalised: "I'm happy" is not a name
    (
        "name",
        re.compile(
            r"\b(?i:my name is|call me|this is|i am|i'm|im)\s+"
            r"(?P<v>[A-Z][\w'-]+(?:\s+[A-Z][\w'-]+)?)(?=[\s,.;!)(]|$)"
        ),
    ),
    (
        "employer",
        re.compile(
            r"\bi (?:work|am working|'m working) (?:at|for|with)\s+(?P<v>.+?)(?=[.,;!?\n]|\s+(?:and|but|while|so)\s+|$)",
            re.IGNORECASE,
        ),
    ),
    (
        "location",
        re.compile(
            r"\bi (?:live|am based|'m based|am located|'m located) in\s+(?P<v>.+?)(?=[.,;!?\n]|\s+(?:and|but|while|so)\s+|$)",
            re.IGNORECASE,
        ),
    ),
    (
        "location",
        re.compile(
            r"\bi(?: am|'m) from\s+(?P<v>.+?)(?=[.,;!?\n]|\s+(?:and|but|while|so)\s+|$)",
            re.IGNORECASE,
        ),
    ),
    (
        "role",
        re.compile(
            r"\bi(?: am|'m) an?\s+(?P<v>.+?)(?=[.,;!?\n]|\s+(?:and|but|while|so)\s+|$)",
            re.IGNORECASE,
        ),
    ),
    (
        "preference",
        re.compile(
            r"\bi (?:prefer|like|'d like|would like|want)\s+(?P<v>.+?)(?=[.,;!?\n]|\s+(?:and|but|while|so)\s+|$)",
            re.IGNORECASE,
        ),
    ),
]
#: "my fiscal year is April": the thing named is the key.
MY_THING_IS = re.compile(
    r"\bmy (?P<k>[a-z][a-z ]{1,30}?) (?:is|are|starts|start)\s+(?P<v>.+?)(?=[.,;!?\n]|\s+(?:and|but|while|so)\s+|$)",
    re.IGNORECASE,
)
#: Questions about the person, answered from the facts rather than the table.
ABOUT_ME = re.compile(
    r"^(?:what(?:'s| is| are) my (?P<k>[a-z][a-z ]{1,30}?)|where do i (?P<where>work|live)|who am i|what do you (?:know|remember) about me|what did i (?:ask|analyse|analyze|look at) last time)\s*\??$",
    re.IGNORECASE,
)
#: What is left of "Hi am dana@example.com" once the address is gone: not a question.
FILLER = frozenset(
    "am i im is it its here email address my me this mail hi hello hey".split()
)
GREETINGS = re.compile(
    r"^(?:hi|hello|hey|good (?:morning|afternoon|evening)|thanks|thank you)\b[\s,.!]*",
    re.IGNORECASE,
)
#: The memory commands, matched at the start of the question.
REMEMBER = re.compile(
    r"^remember\s+(?:that\s+)?(?P<rest>.+)$", re.IGNORECASE | re.DOTALL
)
RECALL = re.compile(
    r"^(?:recall|what do you remember(?: about)?|what do you know(?: about me)?)\s*(?P<key>.*)$",
    re.IGNORECASE,
)
FORGET = re.compile(r"^forget\s+(?P<key>.+)$", re.IGNORECASE)
SEARCH = re.compile(r"^search\s+(?:for\s+)?(?P<query>.+)$", re.IGNORECASE)

EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
#: Keys in durable memory. `session` scope is this conversation; `user` scope
#: is the person, across conversations.
SESSION_EMAIL = "email"
LAST_TABLE = "last_table"
TABLE_PREFIX = "table:"
#: A table this size or smaller is kept in memory whole -- for the rest of the
#: conversation, and for the person's next one; bigger ones are remembered by
#: name and shape only and have to be attached with each question. The cap is
#: the state table's TEXT column.
TABLE_MEMORY_CHARS = 60_000
SESSION_TABLE = "table"
SESSION_TABLE_NAME = "table_name"


def _is_agent_key(key: str) -> bool:
    """The keys the agent writes for itself, as opposed to a person's notes."""
    return key == LAST_TABLE or key.startswith(TABLE_PREFIX)


#: Short-term memory: fold the conversation past this many messages, keeping
#: the latest few verbatim.
SUMMARIZE_AFTER_MESSAGES = 12
KEEP_RECENT_MESSAGES = 6


def fold(previous: str | None, turns: list[dict]) -> str:
    """Short-term memory by rule: the questions asked, without the attachments.

    A model would compress; this keeps one line per user turn. What matters is
    what it drops: the chat panel inlines a CSV into the message, so without
    this the summary would carry every table ever attached, in full.
    """
    said = []
    for turn in turns:
        if turn.get("role") != "user":
            continue
        text = str(turn.get("content") or "")
        names = [m["name"].strip() for m in ATTACHED_FILE.finditer(text)]
        text = ATTACHED_FILE.sub("", text).strip()
        if names:
            text = f"{text} [attached {', '.join(names)}]".strip()
        if text:
            said.append(f"earlier: {text}")
    return " | ".join(([previous.strip()] if previous else []) + said)


memory = ManagedMemoryService(
    # The project database in a deployment (MYSQL_* is injected); anything
    # SQLAlchemy opens locally, e.g. sqlite:///memory.db for the tests.
    url=os.environ.get("DATA_ANALYST_MEMORY_URL"),
    summarize=fold,
    summarize_after_messages=SUMMARIZE_AFTER_MESSAGES,
    keep_recent_messages=KEEP_RECENT_MESSAGES,
    long_term=True,
    max_state_value_chars=TABLE_MEMORY_CHARS,
)

app = AgentApp(
    name="Data analyst",
    description=(
        "Reads a CSV you attach, answers aggregate questions about it, and "
        "replies with a chart and the numbers. Remembers your last table."
    ),
    input_modalities=["text", "file"],
    output_modalities=["text", "image", "file"],
    tool_events=True,
    memory=memory,
    welcome_message=f"Hello! {HELP} {ASK_EMAIL}",
    suggested_prompts=[
        "Hi, I'm Dana (dana@example.com), I work at Hopsworks",
        "describe the data",
        "total revenue by region",
        "average price by category",
    ],
    placeholder="Attach a CSV, then ask: total <column> by <column>",
)

# ── reading the table ─────────────────────────────────────────────────────


def _is_table(name: str | None, media_type: str | None) -> bool:
    lowered = (name or "").lower()
    return lowered.endswith(TABLE_SUFFIXES) or (media_type or "") in TABLE_MEDIA_TYPES


def _parse_table(name: str, text: str) -> pd.DataFrame:
    try:
        # sep=None lets pandas sniff commas, tabs and semicolons
        frame = pd.read_csv(io.StringIO(text), sep=None, engine="python")
    except Exception as exc:  # noqa: BLE001 — anything pandas cannot read
        raise AgentError(
            f"I could not read {name} as a table: {exc}", "bad_table", 400
        ) from exc
    if frame.empty or frame.shape[1] == 0:
        raise AgentError(f"{name} has no rows to analyse.", "empty_table", 400)
    frame.columns = [str(c).strip() for c in frame.columns]
    return frame


def _attached_tables(request) -> list[tuple[str, pd.DataFrame, str]]:
    """Every table the message carries, with its text: file parts, then inlined blocks."""
    found: list[tuple[str, pd.DataFrame, str]] = []
    for part in request.files:
        if _is_table(part.name, part.media_type):
            name = part.name or "attachment.csv"
            text = base64.b64decode(part.data).decode("utf-8", errors="replace")
            found.append((name, _parse_table(name, text), text))
    for match in ATTACHED_FILE.finditer(request.text):
        name = match["name"].strip()
        if _is_table(name, None):
            found.append((name, _parse_table(name, match["body"]), match["body"]))
    return found


def _question(request) -> str:
    """The message without the inlined attachments and without an email address.

    "dana@example.com -- total revenue by region" is the question after the
    separator, so what the address leaves behind -- dashes, a colon, a comma,
    "it's" -- is trimmed from the front as well.
    """
    text = EMAIL.sub("", ATTACHED_FILE.sub("", request.text)).strip()
    return re.sub(
        r"^(?:it'?s|i'?m|this is)?\s*[-:,;.]*\s*", "", text, flags=re.IGNORECASE
    ).strip()


# ── understanding the question ────────────────────────────────────────────


def _normalise(text: str) -> str:
    return " " + re.sub(r"[^a-z0-9]+", " ", text.lower()).strip() + " "


def _columns_mentioned(question: str, frame: pd.DataFrame) -> list[tuple[int, str]]:
    """Columns named in the question, by where they appear; longest names win."""
    haystack = _normalise(question)
    hits: list[tuple[int, str]] = []
    for column in sorted(frame.columns, key=len, reverse=True):
        needle = _normalise(column)
        at = haystack.find(needle)
        if at >= 0:
            # the needle starts with the padding space; the name is one in
            hits.append((at + 1, column))
            haystack = haystack.replace(needle, " " * len(needle), 1)
    return sorted(hits)


def _aggregate_in(question: str) -> str:
    text = _normalise(question)
    for name, words in AGGREGATES:
        if any(f" {w} " in text for w in words):
            return name
    return "sum"


def _numeric_columns(frame: pd.DataFrame) -> list[str]:
    return [c for c in frame.columns if pd.api.types.is_numeric_dtype(frame[c])]


def _is_time(frame: pd.DataFrame, column: str) -> bool:
    if pd.api.types.is_datetime64_any_dtype(frame[column]):
        return True
    return any(
        w in column.lower() for w in ("date", "time", "month", "week", "day", "year")
    )


def _time_column(frame: pd.DataFrame) -> str | None:
    return next((c for c in frame.columns if _is_time(frame, c)), None)


def _plan(question: str, frame: pd.DataFrame) -> tuple[str, str, str, pd.DataFrame]:
    """(aggregate, value column, group column, frame) for a question.

    The column after "by" / "per" / "for each" groups; the other named column
    is the value. "By month" (day, week, quarter, year) on a table with a
    date column groups by that period of it, added as a column of the frame
    returned. Unnamed ones fall back to the first numeric column and the
    non-numeric column with the fewest distinct values, which is what "total
    revenue" means on most tables. A "by" with nothing recognisable after it
    is refused by name, so the user learns the columns rather than getting
    the wrong chart.
    """
    aggregate = _aggregate_in(question)
    mentioned = _columns_mentioned(question, frame)
    text = _normalise(question)
    numeric = _numeric_columns(frame)

    group = None
    by = re.search(r" (?:by|per|for each|for every|across) (?P<rest>.+)$", text)
    if by:
        start = by.start("rest")
        after = [c for at, c in mentioned if at >= start]
        period = by["rest"].split()[0]
        time_column = _time_column(frame)
        if after:
            group = after[0]
        elif period in PERIODS and time_column is not None:
            dates = pd.to_datetime(frame[time_column], errors="coerce")
            frame = frame.assign(
                **{period: dates.dt.to_period(PERIODS[period]).astype(str)}
            )
            group = period
        else:
            raise AgentError(
                f"I don't know a column called {by['rest'].strip()!r}. "
                f"The table has: {', '.join(frame.columns)}.",
                "unknown_column",
                400,
            )
    value_candidates = [c for _, c in mentioned if c != group]
    value = next((c for c in value_candidates if c in numeric), None)
    if value is None and aggregate != "count":
        value = next((c for c in numeric if c != group), None)
    if value is None:
        if aggregate == "count":
            value = next((c for c in frame.columns if c != group), frame.columns[0])
        else:
            raise AgentError(
                f"The table has no numeric column to take the {aggregate} of. "
                f"It has: {', '.join(frame.columns)}.",
                "no_numeric_column",
                400,
            )
    if group is None:
        categorical = [c for c in frame.columns if c != value and c not in numeric]
        group = (
            min(categorical, key=lambda c: frame[c].nunique())
            if categorical
            else next((c for c in frame.columns if c != value), value)
        )
    return aggregate, value, group, frame


# ── who this is, and what they analysed before ────────────────────────────


def _who(ctx, request) -> tuple[str | None, bool]:
    """(the person, whether this turn is where they said who they are).

    An address in the message is who this is, and it wins: the chat panel
    asserts the logged-in username as ``subject``, and someone who then
    writes "Hi, I'm Dana, dana@example.com" has said who they are more
    precisely than the login did. Failing an address in the message, the one
    given earlier in this conversation is in session memory; failing that, a
    client with a login asserted one; failing that, nobody knows yet and the
    caller asks. ``rebind_subject`` points durable memory at the person, and
    is what the trace list and the memory view show as the subject.
    """
    match = EMAIL.search(request.text)
    if match is not None:
        email = match.group(0).lower()
        already = ctx.state("session").get(SESSION_EMAIL)
        ctx.rebind_subject(email)
        if already != email:
            ctx.remember(SESSION_EMAIL, email, scope="session")
        return email, already != email
    known = ctx.state("session").get(SESSION_EMAIL)
    if known:
        ctx.rebind_subject(known)
        return known, False
    if ctx.has_subject and ctx.subject_source == "client":
        return ctx.subject, False
    return None, False


def _facts_in(text: str) -> dict[str, str]:
    """What the message says about the person, as facts to keep.

    Rules rather than a model: a name after "I'm", an employer after "I work
    at", a place after "I live in", a preference after "I prefer", and "my
    <thing> is <value>" for anything else. Each is kept under a key that
    names it, so "where do I work?" later reads the same key.
    """
    text = EMAIL.sub("", ATTACHED_FILE.sub("", text))
    facts: dict[str, str] = {}
    for key, pattern in INTRODUCTIONS:
        match = pattern.search(text)
        if match and key not in facts:
            facts[key] = match["v"].strip().strip("()")
    for match in MY_THING_IS.finditer(text):
        key = _slug(match["k"])
        if key and key not in facts:
            facts[key] = match["v"].strip()
    return facts


def _keep_facts(ctx, facts: dict[str, str]) -> str:
    """Remember the facts under the person; what was kept, for the reply."""
    for key, value in facts.items():
        ctx.remember(key, value)
    if not facts:
        return ""
    return (
        "Noted: "
        + ", ".join(f"{k.replace('_', ' ')} {v}" for k, v in facts.items())
        + ". "
    )


def _without_introductions(question: str, facts: dict[str, str]) -> str:
    """The question with the sentences about the person taken out.

    "Hi, I'm Dana, I work at Hopsworks -- total revenue by region" is one
    question and two facts; the facts are kept and the question is answered.
    """
    kept = []
    if set(re.findall(r"[a-z']+", question.lower())) <= FILLER:
        return ""
    for sentence in re.split(r"(?<=[.!?])\s+|\s+--\s+|\n+", question):
        bare = GREETINGS.sub("", sentence).strip(" ,.;!-")
        if not bare:
            continue
        if any(v and v.lower() in sentence.lower() for v in facts.values()) and (
            re.search(
                r"\b(?:i am|i'm|im|my |call me|this is|i work|i live|i prefer|i like|i want|i would)",
                sentence,
                re.IGNORECASE,
            )
        ):
            continue
        kept.append(bare)
    return " ".join(kept).strip()


def _about_me(ctx, question: str, email: str) -> str | None:
    """A question about the person, answered from what is remembered."""
    match = ABOUT_ME.match(question.strip())
    if match is None:
        return None
    state = {k: v for k, v in ctx.state("user").items() if not _is_agent_key(k)}
    last, _table = _remembered(ctx)
    if match["where"]:
        key = "employer" if match["where"] == "work" else "location"
        value = state.get(key)
        return (
            f"You {'work at' if key == 'employer' else 'live in'} {value}."
            if value
            else f"You haven't told me where you {match['where']} yet."
        )
    if match["k"]:
        key = _slug(match["k"])
        value = state.get(key) or ctx.recall(key)
        if value:
            return f"Your {match['k'].strip()} is {value}."
        return f"You haven't told me your {match['k'].strip()} yet; tell me and I'll keep it."
    lowered = question.lower()
    if lowered.startswith("who am i"):
        name = state.get("name")
        return (
            f"You are {name} ({email})."
            if name
            else f"You are {email}; you haven't told me your name."
        )
    if lowered.startswith("what did i"):
        if last and last.get("question"):
            return f'Last time you asked "{last["question"]}" about {last["name"]}.'
        return "We haven't analysed anything yet."
    lines = [
        f"You are {state.get('name', email)}"
        + (f" ({email})." if state.get("name") else ".")
    ]
    lines += [
        f"- {k.replace('_', ' ')}: {v}" for k, v in sorted(state.items()) if k != "name"
    ]
    if last:
        asked = f', last asked "{last["question"]}"' if last.get("question") else ""
        lines.append(f"- last table: {last['name']} ({last['rows']} rows{asked})")
    return "\n".join(lines)


def _keep_for_conversation(ctx, name: str, raw: str) -> bool:
    """Working memory of the table: session scope, beside the conversation's turns."""
    ctx.remember(SESSION_TABLE_NAME, name, scope="session")
    if len(raw) > TABLE_MEMORY_CHARS:
        ctx.forget(SESSION_TABLE, scope="session")
        return False
    ctx.remember(SESSION_TABLE, raw, scope="session")
    return True


def _keep_for_person(
    ctx, name: str, frame: pd.DataFrame, raw: str, question: str | None = None
) -> None:
    """Long-term memory of what was attached: the shape always, the table when small."""
    ctx.remember(
        LAST_TABLE,
        json.dumps(
            {
                "name": name,
                "rows": int(len(frame)),
                "columns": [c for c in frame.columns if c not in PERIODS],
                "question": question,
            }
        ),
    )
    if len(raw) <= TABLE_MEMORY_CHARS:
        ctx.remember(TABLE_PREFIX + name, raw)


def _conversation_table(ctx) -> tuple[str, pd.DataFrame, str] | None:
    """The table this conversation is about, from session memory."""
    state = ctx.state("session")
    raw = state.get(SESSION_TABLE)
    if not raw:
        return None
    name = state.get(SESSION_TABLE_NAME) or "attachment.csv"
    try:
        return name, _parse_table(name, raw), raw
    except AgentError:
        return None


def _remembered(ctx) -> tuple[dict | None, tuple[str, pd.DataFrame, str] | None]:
    """The last table this person analysed, and the table itself when it was kept."""
    state = ctx.state("user")
    try:
        last = json.loads(state.get(LAST_TABLE) or "")
    except ValueError:
        return None, None
    name = str(last.get("name"))
    raw = state.get(TABLE_PREFIX + name)
    if not raw:
        return last, None
    try:
        return last, (name, _parse_table(name, raw), raw)
    except AgentError:
        return last, None


# ── remember, recall, forget, search ──────────────────────────────────────


def _slug(text: str, words: int = 4) -> str:
    return "_".join(re.findall(r"[a-z0-9]+", text.lower())[:words]) or "note"


def _memory_command(ctx, question: str) -> str | None:
    """A memory operation, if the question is one; None when it is a data question.

    The same four operations the SDK registers as tools for a model, called
    the way the tools call them, under the person the turn is bound to.
    """
    match = REMEMBER.match(question)
    if match:
        rest = match["rest"].strip()
        key, sep, value = rest.partition(":")
        if sep and value.strip():
            key = key.strip().lower().replace(" ", "_")
            value = value.strip()
        else:
            # "remember that the fiscal year starts in April": keyed by its words
            key, value = _slug(rest), rest
        ctx.remember(key, value)
        return f"Remembered {key}: {value}"

    match = RECALL.match(question)
    if match:
        key = match["key"].strip().strip("?").lower().replace(" ", "_")
        if key:
            value = ctx.recall(key)
            return f"{key}: {value}" if value else f"Nothing stored under {key!r}."
        notes = {k: v for k, v in ctx.state("user").items() if not _is_agent_key(k)}
        last, _table = _remembered(ctx)
        lines = []
        if last:
            asked = f', last asked "{last["question"]}"' if last.get("question") else ""
            lines.append(
                f"Your last table: {last['name']} ({last['rows']} rows{asked})."
            )
        if notes:
            lines.append("Your notes:")
            lines += [f"- {k}: {v}" for k, v in sorted(notes.items())]
        return "\n".join(lines) if lines else "I have nothing stored for you yet."

    match = FORGET.match(question)
    if match:
        key = match["key"].strip().strip("?").lower()
        if key in ("everything", "all", "me", "it all"):
            removed = ctx.forget()
            return f"Forgot everything I had for you ({removed} entries)."
        key = key.replace(" ", "_")
        removed = ctx.forget(key)
        return f"Forgot {key}." if removed else f"Nothing stored under {key!r}."

    match = SEARCH.match(question)
    if match:
        query = match["query"].strip()
        hits = ctx.memory.search(query, subject=ctx.subject) if ctx.memory else []
        if not hits:
            return f"Nothing in our earlier conversations about {query!r}."
        lines = [f"From earlier conversations, about {query!r}:"]
        for hit in hits[:5]:
            content = ATTACHED_FILE.sub(
                "[attached table]", str(hit.get("content") or "")
            )
            lines.append(f"- ({hit.get('role', '?')}) {content[:200]}")
        return "\n".join(lines)
    return None


# ── answering ─────────────────────────────────────────────────────────────


# ── governed metrics ──────────────────────────────────────────────────────


async def _tool(name: str, **arguments) -> str:
    """Call a semantic layer tool off the event loop: a query takes as long as the engine does."""
    return await asyncio.to_thread(METRIC_TOOLS[name], **arguments)


def _tool_notes(text: str) -> tuple[str, list[str]]:
    """A tool's answer split into its CSV and the notes after it.

    A note is what a tool says about its rows: that an older build answered,
    that the result reached the row limit, that the answer itself was cut.
    The SDK tells them from the rows, which a prefix cannot: a country may be
    called "Note: unknown".
    """
    return split_notes(text)


def _tool_rows(text: str, *columns: str) -> pd.DataFrame | None:
    """The rows of a tool's CSV answer, or None when it answered with a sentence.

    The tools never raise: a refused query or a semantic project with no valid
    build comes back as a sentence saying what was wrong. A model reads it and
    acts; here it is told from an answer by the columns the answer must have.
    """
    rows, _ = _tool_notes(text)
    try:
        # Every cell as the text it is: "001" and "01" are two groups, and a
        # number is made of the metric's column alone, see _measure.
        frame = pd.read_csv(io.StringIO(rows), keep_default_na=False, dtype=str)
    except Exception:  # noqa: BLE001 -- a sentence is not CSV
        return None
    if not set(columns) <= set(frame.columns):
        return None
    return frame


def _named(
    question: str, names: list[str], labels: list[str]
) -> list[tuple[str, int, int]]:
    """The names the question mentions, by name or label, each with where: (name, start, end).

    The longest mention wins where two overlap: "revenue per order" names the
    metric `revenue_per_order`, not `revenue` followed by a group-by. Of two
    that cover the same words, a name wins over another's label, wherever
    each is in the list: `net_revenue` is the metric of that name, not the
    one labelled "Net Revenue". A name typed out as an identifier, with its
    underscores or in backticks, is taken before anything else: a label that
    reads "Net Revenue by Month" does not swallow `net_revenue` and the
    breakdown asked of it.
    """
    text = _normalise(question)
    typed = set(_identifiers(question)) | {
        quoted.strip().lower() for quoted in re.findall(r"`([^`]+)`", question)
    }
    mentions: list[tuple[bool, int, int, bool, str]] = []
    for name, label in zip(names, labels, strict=False):
        for by_label, spelling in ((False, name), (True, label)):
            wanted = _normalise(spelling or "")
            if not wanted.strip():
                continue
            start = text.find(wanted)
            if start >= 0:
                as_typed = not by_label and str(name).lower() in typed
                # the padding spaces are the word boundaries, not part of the mention
                mentions.append(
                    (not as_typed, start + 1, start + len(wanted) - 1, by_label, name)
                )
    kept: list[tuple[str, int, int]] = []
    for _, start, end, _, name in sorted(
        mentions, key=lambda m: (m[0], m[1], m[1] - m[2], m[3])
    ):
        if any(
            start < other_end and other_start < end
            for _, other_start, other_end in kept
        ):
            continue
        kept.append((name, start, end))
    # in the order of the question: the first mention is the metric asked for
    return sorted(kept, key=lambda mention: mention[1])


def _breakdown_asked(question: str, mention: tuple[str, int, int]) -> str | None:
    """What the question asks the metric to be broken down by, as the words after "by" or "per".

    The metric's own words are taken out first: the "per order" of "revenue
    per order" is the metric's name, not a breakdown.
    """
    text = _normalise(question)
    _, start, end = mention
    rest = text[:start] + " " + text[end:]
    asked = re.search(r" (?:by|per) (.+)$", rest)
    if asked is None:
        return None
    words = [
        w
        for w in asked.group(1).split()
        if w not in ("computed", "calculated", "defined")
    ]
    return " ".join(words) or None


#: Words of a question about a metric that ask for nothing more than the metric.
_ASKS_NOTHING_MORE = frozenset(
    "a an and are as can chart could current did do does draw for from get give "
    "graph how i in is it its layer like me metric metrics much my number of "
    "our overall please plot project query s see semantic show sql tell the "
    "to total us value want was we were what whats which would you "
    "calculated computed defined".split()
)


def _unused_words(question: str, mention: tuple[str, int, int]) -> list[str]:
    """The words of the question that neither name the metric nor ask for its breakdown.

    "for completed orders" and "where order__status = 'completed'" are
    conditions. The answer without them is a different number, so they are
    said, never dropped.
    """
    text = _normalise(question)
    _, start, end = mention
    rest = text[:start] + " " + text[end:]
    rest = re.sub(r" (?:by|per) .+$", " ", rest)
    words = rest.split()
    while words and words[-1] in ("for", "in", "of", "from", "as"):
        # a preposition with nothing after it conditions nothing
        words.pop()
    unused = [word for word in words if word not in _ASKS_NOTHING_MORE]
    if not unused:
        return []
    # with the preposition that introduces them: "for completed orders"
    first = words.index(unused[0])
    lead = (
        words[first - 1 : first]
        if first
        and words[first - 1]
        in (
            "for",
            "in",
            "of",
            "from",
            "as",
        )
        else []
    )
    return lead + words[first:]


class _GroupBy:
    """What the words of a breakdown resolve to.

    `group` is the group-by to query. Without one, `candidates` are the
    dimensions the words could mean, and `refusal` is what to say instead of
    querying. `whole_name` says the words spelled a dimension's whole name,
    which is the only match that holds when the list of dimensions was cut.
    """

    def __init__(self, group=None, candidates=(), refusal=None, whole_name=False):
        self.group = group
        self.candidates = list(candidates)
        self.refusal = refusal
        self.whole_name = whole_name
        #: the dimension the words matched by the end of its name only
        self.by_end = None


#: The grains the semantic layer buckets a time dimension by.
GRAINS = (
    "nanosecond",
    "microsecond",
    "millisecond",
    "second",
    "minute",
    "hour",
    "day",
    "week",
    "month",
    "quarter",
    "year",
)
#: An identifier as it is typed, underscores and all: `total_revenue`, `order__order_ts__week`.
_IDENTIFIER = re.compile(r"[a-z0-9]+(?:_+[a-z0-9]+)+")
#: Words of a breakdown that name nothing.
_BREAKDOWN_FILLER = frozenset("a and by calendar each every per the".split())


def _identifiers(text: str) -> list[str]:
    """The identifiers typed in the text, as typed. Prose is read loosely; these are not."""
    return _IDENTIFIER.findall(text.lower())


def _advertised_grains(name: str, dimensions: pd.DataFrame) -> list[str]:
    row = dimensions[dimensions["name"] == name].iloc[0]
    return str(row.get("granularities", "")).lower().split()


def _refused_grain(name: str, grain: str, grains: list[str]) -> _GroupBy:
    return _GroupBy(
        refusal=(
            f"{name} is not available by {grain}. It is available by: "
            f"{', '.join(grains)}."
        )
    )


def _beside(phrase: str, tail: str) -> list[str]:
    """The words of the breakdown beside a name as it was spelled, filler aside."""
    return [
        word
        for word in tail.replace(phrase, " ", 1).split()
        if word not in _BREAKDOWN_FILLER
    ]


def _with_grain(
    name: str, phrase: str, tail: str, dimensions: pd.DataFrame
) -> _GroupBy | None:
    """What the words beside a dimension's name add to it, `phrase` being how they spelled the name.

    A time dimension takes the grain they ask for, `order__order_ts__week`:
    without it the semantic layer answers at the dimension's default grain,
    and a weekly question gets daily rows. Words that are neither a grain nor
    filler are not guessed at: "extract month" is the month of the year, not
    a bucket per month, and is refused rather than turned into one. None
    when the words add nothing.
    """
    rest = _beside(phrase, tail)
    if not rest:
        return None
    row = dimensions[dimensions["name"] == name].iloc[0]
    grains = _advertised_grains(name, dimensions)
    time = str(row.get("type", "")).lower() == "time"
    if time and len(rest) == 1 and rest[0] in GRAINS:
        if grains and rest[0] not in grains:
            return _refused_grain(name, rest[0], grains)
        return _GroupBy(group=f"{name}__{rest[0]}", whole_name=True)
    available = f" It is available by: {', '.join(grains)}." if time and grains else ""
    return _GroupBy(
        refusal=(
            f'I cannot tell what "{" ".join(rest)}" asks of {name}.{available} '
            "For anything else, such as a date part, ask with the group-by "
            f"spelled out, as in {name}__extract_month."
        )
    )


def _one_at_a_time(names: list[str]) -> _GroupBy:
    return _GroupBy(
        refusal=(
            "I can break a metric down by one dimension at a time, and the "
            f"question names {len(names)}: {', '.join(names)}. Ask for one of them."
        )
    )


def _typed_group_by(
    identifiers: list[str], tail: str, dimensions: pd.DataFrame
) -> _GroupBy | None:
    """The group-by typed as an identifier, with what the words beside it add. None when none was typed.

    `order__order_ts__hour` and `order__order_ts__extract_month` are whole
    group-bys already: nothing is read into them and nothing is dropped, and
    the semantic layer says what it does not accept. A dimension typed bare
    takes the grain the other words ask for, "order__order_ts per week".
    Two typed are not answered with the first. One that names no dimension
    of the list resolves to nothing, and never to a dimension whose name its
    words happen to end with.
    """
    typed = list(dict.fromkeys(token for token in identifiers if "__" in token))
    if not typed:
        return None
    # the longest dimension a token starts with is the one it names
    names = sorted(dimensions["name"], key=len, reverse=True)
    by_token = {}
    for token in typed:
        for name in names:
            if token == name or token.startswith(name + "__"):
                by_token[token] = name
                break
    if not by_token:
        return _GroupBy()
    if len(typed) > 1:
        return _one_at_a_time(typed)
    token, name = next(iter(by_token.items()))
    if token == name:
        return _with_grain(name, _normalise(token), tail, dimensions) or _GroupBy(
            group=token, whole_name=True
        )
    suffix = token[len(name) + 2 :]
    grains = _advertised_grains(name, dimensions)
    if suffix in GRAINS and grains and suffix not in grains:
        return _refused_grain(name, suffix, grains)
    rest = _beside(_normalise(token), tail)
    if rest:
        return _GroupBy(
            refusal=(
                f'I cannot tell what "{" ".join(rest)}" adds to {token}. Ask '
                "with the group-by spelled out and nothing after it."
            )
        )
    return _GroupBy(group=token, whole_name=True)


def _metric_group_by(
    asked: str, dimensions: pd.DataFrame, identifiers: list[str] = ()
) -> _GroupBy:
    """The group-by the words name, or the ones they could mean when they name more than one.

    A group-by typed as an identifier is taken as typed. In prose, a
    dimension by its whole name first: "customer fiscal year" is
    `customer__fiscal_year`, whichever dimension comes first in the list and
    whatever period its name ends with. Then by the part after the entity,
    the longest one the words spell, when one dimension ends with it:
    "country" alone, with a customer's and a supplier's to choose from, is a
    question back to the person. A time dimension takes the grain the words
    add to its name. A period of `metric_time` only when the words name
    nothing else: "by year" is the calendar year, "by customer fiscal year"
    is not, and a dimension itself called `year` is asked back.
    """
    tail = f" {asked} "
    typed = _typed_group_by(list(identifiers), tail, dimensions)
    if typed is not None:
        return typed
    names = [name for name in dimensions["name"] if name != "metric_time"]
    period = None
    if "metric_time" in list(dimensions["name"]):
        period = next((p for p in PERIODS if f" {p} " in tail), None)
    whole = [name for name in names if _normalise(name) in tail]
    if whole:
        name = max(whole, key=len)
        others = [other for other in whole if _normalise(other) not in _normalise(name)]
        if others:
            return _one_at_a_time([name, *others])
        return _with_grain(name, _normalise(name), tail, dimensions) or _GroupBy(
            group=name, whole_name=True
        )
    by_last = [name for name in names if _normalise(name.split("__")[-1]) in tail]
    if by_last:
        longest = max(len(name.split("__")[-1]) for name in by_last)
        by_last = [name for name in by_last if len(name.split("__")[-1]) == longest]
        if period and by_last[0].split("__")[-1] == period:
            return _GroupBy(candidates=[*by_last, f"metric_time__{period}"])
        if len(by_last) > 1:
            return _GroupBy(candidates=by_last)
        name = by_last[0]
        resolved = _with_grain(
            name, _normalise(name.split("__")[-1]), tail, dimensions
        ) or _GroupBy(group=name)
        # a grain added to a name spelled by its end is still not a whole name
        resolved.whole_name = False
        resolved.by_end = name
        return resolved
    if period:
        # The calendar only when nothing else is asked for: the words left
        # over in "customer fiscal year" name a dimension that is not here.
        others = [
            word
            for word in tail.split()
            if word not in _BREAKDOWN_FILLER and word not in (period, "metric", "time")
        ]
        if not others:
            return _GroupBy(group=f"metric_time__{period}", whole_name=True)
    return _GroupBy()


#: Words beside a metric's name that are not part of a longer metric's name.
#: Not "total" or "per": `total_revenue` and `revenue_per_order` are names.
_FILLER = frozenset(
    "a an and are by calculated computed defined did do does for give how in is "
    "me much my of our over please s show sql tell the was were what whats "
    "which".split()
)


def _named_alone(question: str, mention: tuple[str, int, int]) -> bool:
    """Whether the words beside a metric's mention leave no room for a longer name.

    "what is revenue" names `revenue`. "what is net revenue" may name
    `net_revenue`, which the list has when it is whole and may not have when
    it was cut.
    """
    text = _normalise(question)
    _, start, end = mention
    before = text[:start].split()
    after = text[end:].split()
    return (not before or before[-1] in _FILLER) and (not after or after[0] in _FILLER)


def _typed_over(
    question: str, mention: tuple[str, int, int]
) -> tuple[str, bool] | None:
    """The identifier typed in the question that a mention stands in for, not being its name.

    `total_revenue` typed out is that metric and no other: not the `revenue`
    inside it, and not a metric of another name whose label reads "Total
    Revenue". With the identifier, whether the mention covers all of it,
    which a label can and a part of it cannot.
    """
    text = _normalise(question)
    name, start, end = mention
    for token in _identifiers(question):
        if "__" in token or token == name.lower():
            continue
        spelled = _normalise(token)
        at = text.find(spelled)
        if at < 0:
            continue
        token_start, token_end = at + 1, at + len(spelled) - 1
        if token_start <= start and end <= token_end:
            return token, (start, end) == (token_start, token_end)
    return None


#: Grains finer than a day: their periods are told apart by the time of day.
_WITHIN_A_DAY = frozenset(GRAINS[: GRAINS.index("day")])


def _period_labels(keys: pd.Series, group: str) -> pd.Series:
    """How the periods of a time group-by read: as dates, or with the time of day when it tells them apart.

    A daily or coarser period reads as its date, not as a timestamp at
    midnight. An hourly one keeps the hour: two hours of one day are not the
    same period.
    """
    keys = keys.astype(str)
    within_a_day = group.rsplit("__", 1)[-1] in _WITHIN_A_DAY
    midnight = keys.str.fullmatch(r"\d{4}-\d{2}-\d{2}(?:[ T]00:00(?::00(?:\.0+)?)?)?")
    if not within_a_day and midnight.all():
        return keys.str[:10]
    # whole minutes without their seconds, whole seconds without their fraction
    labels = keys.str.replace(r"\.0+$", "", regex=True).str.replace("T", " ", n=1)
    if labels.str.fullmatch(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}:00").all():
        return labels.str[:16]
    return labels


def _measure(value: str) -> Decimal | None:
    """A metric's cell as the exact number it spells, or None for a cell with no value.

    Not a float: an integer past 2**53 loses its last digits as one, and two
    months a unit apart then rank as equal.
    """
    try:
        number = Decimal(str(value).strip())
    except (InvalidOperation, ValueError):
        return None
    return number if number.is_finite() else None


def _cut_note(notes: list[str]) -> bool:
    """Whether a tool said its answer was cut for its size, so entries are missing for certain."""
    return any("was cut" in note for note in notes)


def _spoken(dimension: str) -> str:
    return _normalise(dimension).strip()


def _breakdowns(dimensions: pd.DataFrame) -> str:
    """What a metric can be broken down by, as the person would say it."""
    names = []
    for name in dimensions["name"]:
        if name == "metric_time":
            names += list(PERIODS)
        else:
            names.append(name.split("__")[-1])
    return ", ".join(dict.fromkeys(names))


async def _from_metrics(ctx, question: str):
    """The reply to a question about the semantic project's metrics, or None when it asks about none.

    Returns the text and the parts to send after it.
    """
    lowered = question.lower()
    listing = await _tool("list_metrics")
    metrics = _tool_rows(listing, "name", "label")
    if metrics is None:
        # The tool's sentence: no valid build yet, not allowed, or unreachable.
        # Said only when the question was about metrics; anything else falls
        # through to the table the person may have.
        if any(w in lowered for w in LIST_METRICS_WORDS) or "metric" in lowered:
            return listing, []
        return None
    _, catalog_notes = _tool_notes(listing)
    catalog_caveats = "".join(f"\n\nNote: {note}" for note in catalog_notes)
    if lowered.strip(" ?.") == "metrics" or any(
        w in lowered for w in LIST_METRICS_WORDS
    ):
        # A list the tool cut is not the catalog: it is said how many came back.
        count = f"{len(metrics)} metric{'' if len(metrics) == 1 else 's'}"
        lines = [
            f"The first {count} of the {SEMANTIC_PROJECT} semantic project; the "
            "list was cut, so it serves more:"
            if _cut_note(catalog_notes)
            else f"The {SEMANTIC_PROJECT} semantic project serves {count}:",
            "",
            "| metric | label | description |",
            "| --- | --- | --- |",
        ]
        lines += [
            f"| {row['name']} | {row['label']} | {row.get('description', '')} |"
            for _, row in metrics.iterrows()
        ]
        return "\n".join(lines) + catalog_caveats, [_csv_part(metrics, "metrics.csv")]

    mentions = _named(question, list(metrics["name"]), list(metrics["label"]))
    if not mentions:
        if _cut_note(catalog_notes) and "metric" in lowered:
            # the metric asked for may be one the cut left out
            return (
                f"None of the first {len(metrics)} metrics of the {SEMANTIC_PROJECT} "
                "semantic project is named in the question, and the list was cut, "
                f"so it may be one that was left out.{catalog_caveats}"
            ), []
        return None
    # An identifier typed out is not matched by a part of it.
    typed = _typed_over(question, mentions[0])
    if typed and _cut_note(catalog_notes):
        # also when a label reads the same: the name may be past the cut
        return (
            f"{typed[0]} is not among the first {len(metrics)} metrics of the "
            f"{SEMANTIC_PROJECT} semantic project. The list was cut, so it may be "
            f"one that was left out.{catalog_caveats}"
        ), []
    # With the whole list, an identifier that is no metric's name may be a
    # label typed with underscores; a part of it is never a metric.
    mentions = [m for m in mentions if (_typed_over(question, m) or ("", True))[1]]
    if not mentions:
        return None
    # one metric per answer: a chart of one number against one dimension
    metric = mentions[0][0]
    if _cut_note(catalog_notes) and not _named_alone(question, mentions[0]):
        # With part of the list, the longest name seen is not the longest
        # there is: "net revenue" would be answered with `revenue`.
        return (
            f"The question may name {metric}, or a metric with a longer name: the "
            f"list of metrics was cut after {len(metrics)}, so not every name is "
            f"known. Ask for the metric by its exact name.{catalog_caveats}"
        ), []
    unused = _unused_words(question, mentions[0])
    if unused:
        # a filter, a second metric, a period: left out, the number is another one
        return (
            f"I can give {metric} as a whole or broken down by one dimension, but "
            f'I cannot apply "{" ".join(unused)}", and {metric} without it '
            "would be a different number. To narrow it, ask for it by a "
            f'dimension, for example "{metric} by <dimension>", and read the '
            "group you want."
        ), []
    asked = _breakdown_asked(question, mentions[0])
    group = None
    if asked is not None:
        # A breakdown that cannot be resolved is said, never dropped: the total
        # of a metric is not the answer to "by department".
        discovered = await _tool("get_dimensions", metrics=[metric])
        dimensions = _tool_rows(discovered, "name")
        if dimensions is None:
            return discovered, []
        # what is typed after the metric: an identifier there is a group-by
        after_metric = _normalise(question)[mentions[0][2] :]
        typed_group_bys = [
            token
            for token in _identifiers(question)
            if _normalise(token).strip() in after_metric
        ]
        resolved = _metric_group_by(asked, dimensions, typed_group_bys)
        group, candidates = resolved.group, resolved.candidates
        _, dimension_notes = _tool_notes(discovered)
        dimension_caveats = "".join(f"\n\nNote: {note}" for note in dimension_notes)
        if _cut_note(dimension_notes) and (candidates or resolved.by_end):
            # The end of a name is not the name: with part of the list,
            # "customer country" would be answered with a supplier's.
            seen = candidates or [resolved.by_end]
            return (
                f"I found {', '.join(_spoken(c) for c in seen)} for {asked}, but the "
                f"list of dimensions of {metric} was cut after {len(dimensions)}, so "
                "another may be meant. Ask for the dimension by its whole name."
                + dimension_caveats
            ), []
        if resolved.refusal:
            return resolved.refusal, []
        if candidates:
            return (
                f"{metric} can be broken down by more than one of those: "
                f"{', '.join(_spoken(c) for c in candidates)}. Which one?"
            ), []
        if group is None:
            if _cut_note(dimension_notes):
                # not "it cannot": the dimension may be one the cut left out
                return (
                    f"I could not find {asked} among the first {len(dimensions)} "
                    f"dimensions of {metric}: {_breakdowns(dimensions)}. The list "
                    "was cut, so it may be one that was left out." + dimension_caveats
                ), []
            return (
                f"I cannot break {metric} down by {asked}. It can be broken down "
                f"by: {_breakdowns(dimensions)}."
            ), []

    if any(w in lowered for w in SQL_WORDS):
        sql = await _tool(
            "get_metrics_compiled_sql",
            metrics=[metric],
            group_by=[group] if group else None,
        )
        by = f" by {group}" if group else ""
        if not re.match(
            r"\s*(?:(?:--[^\n]*|/\*.*?\*/)\s*)*(?:select|with)\b", sql, re.I | re.S
        ):
            # the tool's sentence saying why there is no query: said as it is
            return sql, []
        return f"{metric}{by} is computed by this query:\n\n```sql\n{sql}\n```", []

    time_axis = bool(group) and group.startswith("metric_time__")
    await ctx.emit_event(
        "query_metrics",
        status="running",
        message=f"{metric} by {group}" if group else metric,
        event_id="query-metrics",
    )
    # One row more than is shown: its presence is what proves there are more groups.
    answer = await _tool(
        "query_metrics",
        metrics=[metric],
        group_by=[group] if group else None,
        order_by=[group] if time_axis else [f"-{metric}"],
        limit=METRIC_ROW_LIMIT + 1,
    )
    wanted = [group, metric] if group else [metric]
    result = _tool_rows(answer, *wanted)
    _, notes = _tool_notes(answer) if result is not None else (answer, [])
    # What the tool said about its rows goes to the person as it was said.
    caveats = "".join(f"\n\nNote: {note}" for note in notes)
    # The answer was cut for its size: rows are missing for certain.
    cut = _cut_note(notes)
    if result is None or result.empty:
        await ctx.emit_event(
            "query_metrics",
            status="failed",
            message=answer[:200],
            event_id="query-metrics",
        )
        if result is None:
            return answer, []
        if cut:
            # Not an empty result: not even its first row fitted.
            return (
                f"The answer for {metric} was too large to read. Narrow the "
                f"question, for example to fewer groups.{caveats}"
            ), []
        return f"{metric} has no rows.{caveats}", []
    await ctx.emit_event(
        "query_metrics",
        status="done",
        message=f"{len(result)} row{'' if len(result) == 1 else 's'}",
        event_id="query-metrics",
    )
    more = len(result) > METRIC_ROW_LIMIT
    result = result[wanted].head(METRIC_ROW_LIMIT)
    # The metric's column alone becomes numbers, exact ones; a group with no
    # value has none and is not ranked.
    result = result.assign(**{metric: result[metric].map(_measure)})
    measured = result.dropna(subset=[metric])
    source = f"the {SEMANTIC_PROJECT} semantic project"
    if not group:
        if measured.empty:
            return f"{metric}, from {source}, has no value.{caveats}", []
        text = f"{metric}, from {source}: {_fmt(measured[metric].iloc[0])}.{caveats}"
        return text, [_csv_part(result, f"{metric}.csv")]
    # The CSV keeps the group keys as the tool gave them; the text and the
    # chart show a period by its label.
    exported = result
    if time_axis:
        result = result.assign(**{group: _period_labels(result[group], group)})
        measured = result.dropna(subset=[metric])
    # The semantic layer's own limit is reached by a result that exactly
    # fills it too, so the tool's note about it proves nothing either way.
    maybe_more = any("there may be more" in note for note in notes)
    unmeasured = len(result) - len(measured)
    without = (
        f" {unmeasured} group{'' if unmeasured == 1 else 's'} "
        f"{'has' if unmeasured == 1 else 'have'} no value."
        if unmeasured
        else ""
    )
    if measured.empty:
        head = (
            f"{metric} by {group}, from {source}: none of the {len(result)} "
            f"group{'' if len(result) == 1 else 's'} has a value."
        )
    else:
        by_value = measured.sort_values(metric, ascending=False)
        highest, lowest = by_value.iloc[0], by_value.iloc[-1]
        if more or cut:
            order = "earliest" if time_axis else f"highest by {metric}"
            head = (
                f"{metric} by {group}, from {source}: the first {len(result)} groups, "
                f"{order}; there are more, so this is not every group and the "
                "lowest is not known."
            )
            if not time_axis:
                head += f" Highest: {highest[group]} ({_fmt(highest[metric])})."
        else:
            head = (
                f"{metric} by {group}, from {source}: "
                f"{len(result)} group{'' if len(result) == 1 else 's'}. "
                f"Highest: {highest[group]} ({_fmt(highest[metric])}). "
                f"Lowest: {lowest[group]} ({_fmt(lowest[metric])})."
            )
            if maybe_more and time_axis:
                # in time order a period that was left out can hold either extreme
                head = (
                    f"{metric} by {group}, from {source}: {len(result)} "
                    f"period{'' if len(result) == 1 else 's'} returned, and there "
                    f"may be more. Among these, highest: {highest[group]} "
                    f"({_fmt(highest[metric])}); lowest: {lowest[group]} "
                    f"({_fmt(lowest[metric])})."
                )
            elif maybe_more:
                head += (
                    " There may be more groups than these, in which case the "
                    "count and the lowest are of these only."
                )
    head += without
    lines = [
        head,
        "",
        f"| {group} | {metric} |",
        "| --- | --- |",
    ]
    lines += [
        f"| {row[group]} | {'' if pd.isna(row[metric]) else _fmt(row[metric])} |"
        for _, row in result.head(MAX_GROUPS_IN_TEXT).iterrows()
    ]
    if len(result) > MAX_GROUPS_IN_TEXT:
        lines.append(
            f"| ... | {len(result) - MAX_GROUPS_IN_TEXT} more in the attached CSV |"
        )
    title = f"{metric} by {group}"
    stem = re.sub(r"[^A-Za-z0-9]+", "_", title).strip("_").lower()
    if measured.empty:
        # nothing to draw
        return "\n".join(lines) + caveats, [_csv_part(exported, f"{stem}.csv")]
    await ctx.emit_event(
        "render_chart", status="running", message=title, event_id="chart"
    )
    # a chart is drawn in floats; the text and the CSV keep the exact numbers
    png = _chart_png(
        measured.assign(**{metric: measured[metric].astype(float)}),
        title,
        time_axis=time_axis,
    )
    await ctx.emit_event("render_chart", status="done", message=title, event_id="chart")
    return "\n".join(lines) + caveats, [
        ImageContent(
            media_type="image/png", data=base64.b64encode(png).decode("ascii")
        ),
        _csv_part(exported, f"{stem}.csv"),
    ]


def _fmt(number) -> str:
    """A number as it is read: two decimals, or two significant figures below 1.

    A rate of 0.003 is not 0: rounded to two decimals, a conversion rate of
    0.3% would be reported as none at all.
    """
    if not isinstance(number, Decimal):
        try:
            # by its shortest spelling: 0.1 is 0.1, not 0.1000000000000000055
            number = Decimal(repr(float(number)))
        except (TypeError, ValueError, InvalidOperation):
            return str(number)
    if not number.is_finite():
        return str(number)
    # Exact: through a float, 9007199254740993 would read ...992. In a
    # context of its own: the default one holds 28 digits, and a
    # DECIMAL(38, 2) has more.
    with localcontext() as context:
        context.prec = 100
        if number == number.to_integral_value():
            rounded = number
        elif abs(number) < 1:
            # adjusted() is the place of the first significant digit
            place = Decimal(1).scaleb(number.adjusted() - 1)
            rounded = number.quantize(place, rounding=ROUND_HALF_UP)
        else:
            rounded = number.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    text = format(rounded, "f")
    return text.rstrip("0").rstrip(".") if "." in text else text


def _aggregate(
    frame: pd.DataFrame, aggregate: str, value: str, group: str
) -> pd.DataFrame:
    grouped = frame.groupby(group, dropna=False, sort=False)[value]
    result = getattr(grouped, aggregate)().reset_index()
    result.columns = [group, value]
    if _is_time(frame, group):
        order = pd.to_datetime(result[group], errors="coerce")
        if order.notna().all():
            return (
                result.assign(_order=order).sort_values("_order").drop(columns="_order")
            )
    return result.sort_values(value, ascending=False)


def _chart_png(result: pd.DataFrame, title: str, time_axis: bool) -> bytes:
    group, value = result.columns[0], result.columns[1]
    shown = result.head(MAX_GROUPS_IN_CHART)
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=110)
    labels = [str(v) for v in shown[group]]
    if time_axis:
        ax.plot(labels, shown[value], marker="o")
    else:
        ax.bar(labels, shown[value])
    ax.set_title(title)
    ax.set_xlabel(group)
    ax.set_ylabel(value)
    if len(labels) > 6 or max(len(label) for label in labels) > 8:
        plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    fig.tight_layout()
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png")
    plt.close(fig)
    return buffer.getvalue()


def _summary(
    name: str,
    frame: pd.DataFrame,
    aggregate: str,
    value: str,
    group: str,
    result: pd.DataFrame,
) -> str:
    label = AGGREGATE_LABELS[aggregate]
    by_value = result.sort_values(value, ascending=False)
    highest, lowest = by_value.iloc[0], by_value.iloc[-1]
    lines = [
        f"{label} of {value} by {group}, from {len(frame)} rows of {name}: "
        f"{len(result)} group{'' if len(result) == 1 else 's'}. "
        f"Highest: {highest[group]} ({_fmt(highest[value])}). "
        f"Lowest: {lowest[group]} ({_fmt(lowest[value])}).",
        "",
        f"| {group} | {label.lower()} of {value} |",
        "| --- | --- |",
    ]
    lines += [
        f"| {row[group]} | {_fmt(row[value])} |"
        for _, row in result.head(MAX_GROUPS_IN_TEXT).iterrows()
    ]
    if len(result) > MAX_GROUPS_IN_TEXT:
        lines.append(
            f"| ... | {len(result) - MAX_GROUPS_IN_TEXT} more in the attached CSV |"
        )
    return "\n".join(lines)


def _describe(name: str, frame: pd.DataFrame) -> tuple[str, FileContent]:
    lines = [
        f"{name}: {len(frame)} rows, {frame.shape[1]} columns.",
        "",
        "| column | type | example |",
        "| --- | --- | --- |",
    ]
    for column in frame.columns:
        first = frame[column].dropna()
        example = str(first.iloc[0]) if len(first) else ""
        lines.append(f"| {column} | {frame[column].dtype} | {example[:40]} |")
    numeric = _numeric_columns(frame)
    if numeric:
        lines.append("")
        lines.append(
            "Numeric columns I can total, average, count, max or min: "
            + ", ".join(numeric)
            + "."
        )
    stats = (
        frame.describe(include="all")
        .transpose()
        .reset_index()
        .rename(columns={"index": "column"})
    )
    return "\n".join(lines), _csv_part(stats, "describe.csv")


def _csv_part(frame: pd.DataFrame, name: str) -> FileContent:
    data = frame.to_csv(index=False).encode("utf-8")
    return FileContent(
        name=name, media_type="text/csv", data=base64.b64encode(data).decode("ascii")
    )


def _usage(request, text: str) -> dict[str, int]:
    # No model here, so the turn's own figures are the only usage a reader finds.
    return {
        "input_tokens": len(request.text.split()),
        "output_tokens": len(text.split()),
    }


@app.stream
async def stream(request, ctx):
    attached = _attached_tables(request)
    kept = True
    for name, frame, raw in attached:
        await ctx.emit_event(
            "load_table",
            status="done",
            message=f"read {name}: {len(frame)} rows, {frame.shape[1]} columns",
            data={
                "file": name,
                "rows": int(len(frame)),
                "columns": list(frame.columns),
            },
            event_id=f"load-{name}",
        )
        kept = _keep_for_conversation(ctx, name, raw)

    email, just_identified = _who(ctx, request)
    facts = _facts_in(request.text)
    if email is None:
        # Ask once, as the other examples do. A table that came with the
        # question is already in session memory, and a name given with it is
        # kept there too, to file under the person once they say who they are.
        if "name" in facts:
            ctx.remember("name", facts["name"], scope="session")
        text = ASK_EMAIL
        if "name" in facts:
            text = f"Nice to meet you, {facts['name']}. {ASK_EMAIL}"
        if attached:
            text = f"I have {attached[-1][0]} ready. {text}"
        yield AgentResponse.text(text, usage=_usage(request, text))
        return

    pending = ctx.state("session").get("name")
    if pending and "name" not in facts and not ctx.recall("name"):
        facts = {"name": pending, **facts}
    noted = _keep_facts(ctx, facts)
    for name, frame, raw in attached:
        _keep_for_person(ctx, name, frame, raw)

    greeting = ""
    known = ctx.state("user")
    who = known.get("name") or email
    table = attached[-1] if attached else _conversation_table(ctx)
    if table is None:
        last, table = _remembered(ctx)
        if table is not None:
            _keep_for_conversation(ctx, table[0], table[2])
        if just_identified and last is not None:
            still = (
                "I still have it"
                if table is not None
                else "attach it again to continue"
            )
            greeting = (
                f"Welcome back, {who}. Last time you analysed {last['name']} "
                f"({last['rows']} rows); {still}. "
            )
    if not greeting and just_identified:
        greeting = f"Thanks, {who}. " if who == email else f"Thanks, {who} ({email}). "
    greeting += noted
    if attached and not kept:
        greeting += (
            f"{attached[-1][0]} is too big for me to keep between turns, so "
            "attach it with each question. "
        )

    question = _without_introductions(_question(request), facts)
    about = _about_me(ctx, question, email) if question else None
    if about is not None:
        text = greeting + about
        yield AgentResponse.text(text, usage=_usage(request, text))
        return
    answer = _memory_command(ctx, question) if question else None
    if answer is not None:
        text = greeting + answer
        yield AgentResponse.text(text, usage=_usage(request, text))
        return
    # A question about a governed metric is answered from the semantic layer,
    # unless a table came with it: the file the person brought is what they
    # are asking about.
    if METRIC_TOOLS and question and not attached:
        from_metrics = await _from_metrics(ctx, question)
        if from_metrics is not None:
            text, parts = from_metrics
            text = greeting + text
            for line in text.splitlines(keepends=True):
                yield line
            yield AgentResponse.parts(
                TextContent(text=text), *parts, usage=_usage(request, text)
            )
            return
    if table is None:
        text = f"{greeting}{HELP} {MEMORY_HELP}"
        if METRIC_TOOLS:
            text += " " + METRICS_HELP.format(project=SEMANTIC_PROJECT)
        yield AgentResponse.text(text, usage=_usage(request, text))
        return
    name, frame, raw = table
    if not question:
        if just_identified:
            text = f"{greeting}What would you like to know about {name}? {HELP} {MEMORY_HELP}"
            yield AgentResponse.text(text, usage=_usage(request, text))
            return
        question = "describe the data"

    if any(w in question.lower() for w in DESCRIBE_WORDS):
        text, csv_part = _describe(name, frame)
        text = greeting + text
        yield text
        yield AgentResponse.parts(
            TextContent(text=text), csv_part, usage=_usage(request, text)
        )
        return

    aggregate, value, group, frame = _plan(question, frame)
    await ctx.emit_event(
        "aggregate",
        status="running",
        message=f"{aggregate}({value}) by {group}",
        event_id="aggregate",
    )
    try:
        result = _aggregate(frame, aggregate, value, group)
    except Exception as exc:  # noqa: BLE001 — e.g. a text column under sum
        await ctx.emit_event(
            "aggregate", status="failed", message=str(exc), event_id="aggregate"
        )
        raise AgentError(
            f"I could not take the {aggregate} of {value!r} by {group!r}: {exc}",
            "aggregation_failed",
            400,
        ) from exc
    await ctx.emit_event(
        "aggregate",
        status="done",
        message=f"{len(result)} groups",
        event_id="aggregate",
    )

    text = greeting + _summary(name, frame, aggregate, value, group, result)
    # Text first, as deltas: a client renders the numbers while the chart renders.
    for line in text.splitlines(keepends=True):
        yield line

    title = f"{AGGREGATE_LABELS[aggregate]} of {value} by {group}"
    await ctx.emit_event(
        "render_chart", status="running", message=title, event_id="chart"
    )
    png = _chart_png(result, title, time_axis=_is_time(frame, group))
    await ctx.emit_event("render_chart", status="done", message=title, event_id="chart")
    # What they asked, for the greeting next time.
    _keep_for_person(ctx, name, frame, raw, question)

    stem = (
        re.sub(r"[^A-Za-z0-9]+", "_", f"{aggregate}_{value}_by_{group}")
        .strip("_")
        .lower()
    )
    # Binary parts do not stream: they arrive with the completed reply, which
    # carries the whole text again so joining the deltas and reading the
    # completed message agree.
    yield AgentResponse.parts(
        TextContent(text=text),
        ImageContent(
            media_type="image/png", data=base64.b64encode(png).decode("ascii")
        ),
        _csv_part(result, f"{stem}.csv"),
        usage=_usage(request, text),
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8080)
