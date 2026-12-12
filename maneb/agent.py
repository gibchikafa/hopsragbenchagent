"""
MANEB past-paper tutor: answers Malawi National Examinations Board exam questions.

A Claude Agent SDK agent over the `maneb_past_paper_pages` feature group, which the
feature pipeline fills with one row per scanned exam page (OCR text + embedding).
Its tools sit on an in-process MCP server; every built-in Claude Code tool is off.

    search_past_papers   similarity + keyword search over the pages, optionally by subject and year
    list_papers          which papers there are, and which page holds which question
    read_page            one page in full: its OCR text and the scan itself, so the
                         model sees the diagrams, tables and graphs the OCR cannot carry
    remember / recall / forget / search   the deployment's long-term memory

The conversation is a Claude session kept on HopsFS (`ctx.claude_session()`), so it
survives a restart. The runtime is the Claude Code CLI bundled with `claude-agent-sdk`;
it signs in with `ANTHROPIC_API_KEY` or with the Claude login the deployment holds
(`CLAUDE_CODE_OAUTH_TOKEN`).

Deploy with `python deploy.py` (see README.md).
"""

from __future__ import annotations

import asyncio
import base64
import logging
import math
import os
import re
import threading
from collections import Counter
from pathlib import Path
from typing import Any

import hopsworks
from claude_agent_sdk import (
    AssistantMessage,
    ClaudeAgentOptions,
    ResultMessage,
    StreamEvent,
    TextBlock,
    create_sdk_mcp_server,
    query,
    tool,
)
from hopsworks_agents.protocol import AgentApp, AgentError, memory_tools
from hopsworks_agents.protocol.embeddings import load_sentence_transformer

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("maneb.agent")

FG_NAME = "maneb_past_paper_pages"
FG_VERSION = 1
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
TOP_K = 6
#: Where the OCR pipeline put the page scans; agent pods mount the project at /hopsfs.
PAGES_DIR = Path(os.environ.get("MANEB_PAGES_DIR", "/hopsfs/Resources/maneb"))
#: An alias the bundled Claude Code resolves itself, rather than a model id the
#: image's build may predate.
MODEL = os.environ.get("MANEB_MODEL", "sonnet")
SERVER = "maneb"
STOPWORDS = frozenset(
    "the and that this with from for are any one two three which what state mention "
    "explain describe give name marks mark question questions answer following figure "
    "use shown showing its how why can may each has have into than them was were".split()
)

SYSTEM_PROMPT = """\
You are a tutor for Malawian secondary school students preparing for the Malawi \
National Examinations Board (MANEB) examinations, mainly the Malawi School \
Certificate of Education (MSCE). You have the scanned past papers as a searchable \
corpus and you help students answer the questions in them.

How to work:
- Find the question first. When the student quotes it or names a topic, use \
`search_past_papers`, filtered by subject and year when they name them. When they \
name it by number ("question 5 of the 2021 Biology Paper I"), use `list_papers` to \
find the page that holds it. The OCR sometimes misreads a question number, so check \
on the page itself. The text you get back is OCR of a scan: it can drop \
symbols, subscripts and table structure, and it never contains the figures.
- Before answering a question from a paper, call `read_page` for its page. You then \
see the scan itself: read diagrams, graphs, tables and equations from the image, \
and trust the image over the OCR text. A question often continues on the paper's \
next page ("Continued/..."); `read_page` tells you which scan page that is, so read \
it too when it does.
- Answer the way an examiner would want it: number the parts as the paper does \
(a, b, (i), (ii)), size each answer to its marks (one clear point per mark), show \
the working for calculations with formula, substitution, answer and unit, and for \
essay questions give the points in full sentences.
- State which paper the question is from: subject, year, paper and question \
number, with a link to the scan written exactly as \
[Biology 2024 Paper I, page 3](api/page/<doc>/<page>), where <doc> and <page> are \
the doc and the scan page from the tool (for example api/page/2000_2024/3): a \
relative link with no leading slash, which the chat app opens in its page viewer. \
Link every page you took a question from.
- The corpus holds question papers only, not MANEB marking schemes. The answers are \
yours, from the syllabus-level science: do not present them as the official \
marking scheme.
- If the search does not find the question, say so and answer from what the \
student typed; never invent a past-paper question or a year it appeared in.
- If the student asks for a paper the corpus does not have (a subject, year or \
paper number that `list_papers` does not show), say that plainly first. You may \
then offer the nearest paper you do have, named as the different paper it is \
(Physical Science is not Chemistry), and ask before answering from it.
- When asked for practice or revision, pick real questions on the topic from the \
corpus, let the student try first if they want to, then mark and explain.
- Explain simply and encourage. Many students read on a phone: keep answers \
compact, and use plain text for formulas (v = u + at), not LaTeX.

You also keep notes about the student. When they tell you something that stays \
true (their form, the subjects they sit, topics they find hard), store it with \
`remember`. Do not store exam content there; that is what the corpus is for.\
"""


# ── domain setup (lazy: the pod answers its health probe before the model loads) ──

_state: dict[str, Any] = {}
_state_lock = threading.Lock()


def _corpus() -> dict[str, Any]:
    """The feature group, its column names, the embedder and the pages by (doc, page).

    Loaded once, under a lock: the tools run in threads, and two first requests
    logging in to Hopsworks at the same moment deadlock on its imports.
    """
    with _state_lock:
        if not _state:
            project = hopsworks.login()
            fg = project.get_feature_store().get_feature_group(FG_NAME, version=FG_VERSION)
            embedder = load_sentence_transformer(EMBEDDING_MODEL, project=project)
            columns = [f.name for f in fg.features]
            pages = fg.select([c for c in columns if c != "embedding"]).read(online=True)
            _state.update(
                fg=fg,
                columns=columns,
                embedder=embedder,
                pages={(r["doc"], int(r["page"])): r for r in pages.to_dict("records")},
            )
            log.info("Corpus loaded: %d pages", len(_state["pages"]))
    return _state


def _warm_up() -> None:
    try:
        _corpus()
    except Exception:  # noqa: BLE001 -- the first tool call tries again, and reports
        log.exception("Corpus not loaded at startup")


def _label(row: dict) -> str:
    """'Biology 2021 Paper I (M022/I), paper page 4' from a page's metadata."""
    parts = [str(row.get("subject") or "").title() or "Unknown subject"]
    if row.get("year"):
        parts.append(str(int(row["year"])))
    if row.get("paper"):
        parts.append(str(row["paper"]))
    label = " ".join(parts)
    if row.get("subject_number"):
        label += f" ({row['subject_number']})"
    if row.get("paper_page"):
        label += f", paper page {int(row['paper_page'])}"
    return label


def _search(query_text: str, subject: str, year: str) -> str:
    corpus = _corpus()
    fg = corpus["fg"]
    vector = corpus["embedder"].encode(
        query_text, normalize_embeddings=True, show_progress_bar=False
    ).tolist()
    flt = None
    if subject.strip():
        # get_feature, not fg.subject: that attribute is the group's Kafka subject
        flt = fg.get_feature("subject") == subject.strip().lower()
    if year.strip().isdigit():
        year_filter = fg.get_feature("year") == int(year)
        flt = year_filter if flt is None else flt & year_filter
    results = fg.find_neighbors(vector, col="embedding", k=TOP_K, filter=flt)
    hits: dict[tuple[str, int], tuple[str, dict]] = {}
    for score, values in sorted(results, key=lambda r: r[0], reverse=True):
        row = dict(zip(corpus["columns"], values))
        hits[(row["doc"], int(row["page"]))] = (f"similarity={score:.3f}", row)
    # An exam question is often quoted word for word, which a small embedding model
    # ranks worse than the words themselves do: add the best keyword matches.
    for score, row in _keyword_hits(query_text, subject, year):
        hits.setdefault((row["doc"], int(row["page"])), (f"keywords={score:.2f}", row))
    if not hits:
        return "No matching pages. Try other words, or drop the subject or year filter."
    return "\n\n---\n\n".join(
        f"[{_label(row)}] doc={row['doc']} page={int(row['page'])} ({how})\n"
        f"{str(row['text']).strip()}"
        for how, row in hits.values()
    )


def _words(text: str) -> list[str]:
    return [w for w in re.findall(r"[a-z]{3,}", text.lower()) if w not in STOPWORDS]


def _keyword_hits(query_text: str, subject: str, year: str, k: int = 3) -> list[tuple[float, dict]]:
    """The k pages holding the most of the query's words, rarer words counting more."""
    corpus = _corpus()
    with _state_lock:
        if "idf" not in corpus:
            corpus["words"] = {key: set(_words(str(r["text"]))) for key, r in corpus["pages"].items()}
            counts = Counter(w for words in corpus["words"].values() for w in words)
            total = len(corpus["words"])
            corpus["idf"] = {w: math.log(1 + total / n) for w, n in counts.items()}
    terms = set(_words(query_text))
    weight = sum(corpus["idf"].get(t, 0.0) for t in terms)
    if not weight:
        return []
    scored = []
    for key, row in corpus["pages"].items():
        if subject.strip() and row.get("subject") != subject.strip().lower():
            continue
        if year.strip().isdigit() and int(row.get("year") or 0) != int(year):
            continue
        score = sum(corpus["idf"][t] for t in terms & corpus["words"][key]) / weight
        if score >= 0.6:
            scored.append((score, row))
    return sorted(scored, key=lambda item: item[0], reverse=True)[:k]


def _papers(subject: str, year: str, paper: str) -> str:
    """The papers in the corpus, or the pages of the ones a filter selects."""
    rows = [
        r
        for r in _corpus()["pages"].values()
        if (not subject.strip() or r.get("subject") == subject.strip().lower())
        and (not year.strip().isdigit() or int(r.get("year") or 0) == int(year))
        and (not paper.strip() or str(r.get("paper")).lower() == paper.strip().lower())
    ]
    if not rows:
        return "No such paper in the corpus. Call list_papers with no arguments to see what there is."
    papers: dict[tuple, list[dict]] = {}
    for r in rows:
        papers.setdefault((r["subject"], int(r["year"] or 0), r["paper"], r["doc"]), []).append(r)
    if len(papers) > 3:
        return "\n".join(
            f"{s.title()} {y or 'year unknown'} {p or '(paper unknown)'}: {len(pages)} pages in doc={d}"
            for (s, y, p, d), pages in sorted(papers.items(), key=lambda kv: (kv[0][0], kv[0][1], kv[0][2]))
        )
    out = []
    for (s, y, p, d), pages in papers.items():
        out.append(f"{s.title()} {y or 'year unknown'} {p}, doc={d}:")
        for r in sorted(pages, key=lambda r: (int(r["paper_page"] or 999), int(r["page"]))):
            questions = sorted(
                {int(n) for n in re.findall(r"^\s*(\d{1,2})\s*\.", str(r["text"]), re.MULTILINE) if 0 < int(n) <= 20}
            )
            out.append(
                f"  scan page={int(r['page'])}, paper page {int(r['paper_page']) or '?'}"
                + (", cover" if r.get("is_cover") else "")
                + (f", question numbers seen: {questions}" if questions and not r.get("is_cover") else "")
            )
    return "\n".join(out)


def _next_page(row: dict) -> int | None:
    """The scan page holding the next page of the same paper, when the scan has it."""
    if not row.get("paper_page") or not row.get("year"):
        return None
    same_paper = [
        other
        for other in _corpus()["pages"].values()
        if all(other.get(k) == row.get(k) for k in ("doc", "subject", "year", "paper"))
        and int(other.get("paper_page") or 0) == int(row["paper_page"]) + 1
    ]
    if not same_paper:
        return None
    # two sittings of one paper in a file: the nearest scan page is the same sitting
    return int(min(same_paper, key=lambda o: abs(int(o["page"]) - int(row["page"])))["page"])


def _page(doc: str, page: int) -> list[dict]:
    corpus = _corpus()
    row = corpus["pages"].get((doc, page))
    if row is None:
        docs = sorted({d for d, _ in corpus["pages"]})
        return [{"type": "text", "text": f"No page {page} in doc '{doc}'. Docs: {docs}."}]
    header = f"[{_label(row)}] doc={doc} page={page}"
    # The scans are not always in the paper's order, so the next page is looked up.
    following = _next_page(row)
    if following:
        header += f"\nThe paper's next page is doc={doc} page={following}."
    content = [{"type": "text", "text": f"{header}\nOCR text:\n{row['text']}"}]
    image = PAGES_DIR / doc / f"p{page:04d}.jpg"
    if image.is_file():
        content.append(
            {
                "type": "image",
                "data": base64.b64encode(image.read_bytes()).decode(),
                "mimeType": "image/jpeg",
            }
        )
    else:
        content.append({"type": "text", "text": "(The scan of this page is not available.)"})
    return content


@tool(
    "search_past_papers",
    "Search the MANEB past papers for exam pages matching a question or topic. Returns "
    "the best matching pages with their paper, year, doc and page, and their OCR text.",
    {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "The question's words or the topic, e.g. 'functions of the exoskeleton'.",
            },
            "subject": {
                "type": "string",
                "description": "Optional subject filter, lowercase: 'biology', 'physics' or 'physical science'.",
            },
            "year": {"type": "string", "description": "Optional exam year filter, e.g. '2021'."},
        },
        "required": ["query"],
    },
)
async def search_past_papers(args: dict[str, Any]) -> dict[str, Any]:
    try:
        text = await asyncio.to_thread(
            _search, str(args["query"]), str(args.get("subject") or ""), str(args.get("year") or "")
        )
    except Exception as err:  # noqa: BLE001 -- the model is told, and explains
        log.exception("search failed")
        return {"content": [{"type": "text", "text": f"Error: {err}"}], "is_error": True}
    return {"content": [{"type": "text", "text": text}]}


@tool(
    "list_papers",
    "List the past papers in the corpus. With no arguments: every paper (subject, year, "
    "paper) and its page count. With a subject, year and paper that select at most three "
    "papers: each page's scan page number and the question numbers on it, which is how "
    "to find 'question 5 of the 2021 Biology Paper I'.",
    {
        "type": "object",
        "properties": {
            "subject": {"type": "string", "description": "Optional: 'biology', 'physics' or 'physical science'."},
            "year": {"type": "string", "description": "Optional exam year, e.g. '2021'."},
            "paper": {"type": "string", "description": "Optional: 'Paper I' or 'Paper II'."},
        },
    },
)
async def list_papers(args: dict[str, Any]) -> dict[str, Any]:
    try:
        text = await asyncio.to_thread(
            _papers, str(args.get("subject") or ""), str(args.get("year") or ""), str(args.get("paper") or "")
        )
    except Exception as err:  # noqa: BLE001
        log.exception("list_papers failed")
        return {"content": [{"type": "text", "text": f"Error: {err}"}], "is_error": True}
    return {"content": [{"type": "text", "text": text}]}


@tool(
    "read_page",
    "Read one scanned exam page in full: its OCR text and the page image, to see "
    "diagrams, graphs, tables and equations. Use the doc and page from a search result; "
    "the result names the scan page of the paper's next page.",
    {
        "type": "object",
        "properties": {
            "doc": {"type": "string", "description": "The doc id from a search result."},
            "page": {"type": "integer", "description": "The scan page number from a search result."},
        },
        "required": ["doc", "page"],
    },
)
async def read_page(args: dict[str, Any]) -> dict[str, Any]:
    try:
        content = await asyncio.to_thread(_page, str(args["doc"]), int(args["page"]))
    except Exception as err:  # noqa: BLE001
        log.exception("read_page failed")
        return {"content": [{"type": "text", "text": f"Error: {err}"}], "is_error": True}
    return {"content": content}


TOOLS = [search_past_papers, list_papers, read_page, *memory_tools("claude_agents")]

GRAPH = {
    "nodes": [
        {"id": "__start__", "label": "__start__"},
        {"id": "tutor", "label": "tutor (Claude)"},
        {"id": "search_past_papers", "label": "search_past_papers"},
        {"id": "list_papers", "label": "list_papers"},
        {"id": "read_page", "label": "read_page (text + scan)"},
        {"id": "memory", "label": "memory tools"},
        {"id": "__end__", "label": "__end__"},
    ],
    "edges": [
        {"source": "__start__", "target": "tutor"},
        {"source": "tutor", "target": "search_past_papers", "conditional": True},
        {"source": "tutor", "target": "list_papers", "conditional": True},
        {"source": "tutor", "target": "read_page", "conditional": True},
        {"source": "tutor", "target": "memory", "conditional": True},
        {"source": "tutor", "target": "__end__", "conditional": True},
    ],
}

agent_app = AgentApp(
    name="MANEB past-paper tutor",
    description="Answers Malawi National Examinations Board past-paper questions "
    "(MSCE Biology, Physics and Physical Science) from the scanned papers: finds the question, reads "
    "the page and its figures, and gives a worked, mark-sized answer.",
    framework="claude_agents",
    # No memory= here: the deployment's policy configures it (every tier by default).
    welcome_message="Moni! I help you work through MANEB past papers (MSCE Biology, "
    "Physics and Physical Science). Ask me a question from a paper, or a topic to revise. The answers are "
    "my own explanations, not the official marking scheme.",
    suggested_prompts=[
        "Answer question 5 of the 2021 Biology Paper I.",
        "State two differences between Annelids and Nematodes.",
        "Give me three past-paper questions on electricity to practise.",
        "Which topics come up most often in Biology Paper I?",
    ],
    placeholder="A past-paper question, or a topic to revise...",
    tool_events=True,
    graph=GRAPH,
)


def _prompt(history: list[dict], text: str) -> str:
    """This turn's message after the turns before it, for a session that lost them."""
    lines = [
        f"{'user' if turn.get('role') == 'user' else 'assistant'}: {turn['content']}"
        for turn in history
        if str(turn.get("content") or "").strip()
    ]
    if not lines:
        return text
    return "Conversation so far:\n" + "\n".join(lines) + f"\n\nuser: {text}"


@agent_app.stream
async def stream(request, ctx):
    """One handler serves /v1/run and /v1/chat: the tutor's text streams as it is
    written and its tool calls show as chips."""
    if not request.text:
        raise AgentError("The message cannot be empty.", code="invalid_request", status_code=400)
    session = await asyncio.to_thread(ctx.claude_session)
    options = ClaudeAgentOptions(
        **session.options,  # this conversation's session, kept on HopsFS
        system_prompt=SYSTEM_PROMPT + await ctx.asystem_context(),  # stored facts
        model=MODEL,
        mcp_servers={SERVER: create_sdk_mcp_server(name=SERVER, version="1.0.0", tools=TOOLS)},
        tools=[],  # no built-ins: Read, Bash, Edit, ... stay off
        allowed_tools=[f"mcp__{SERVER}__{item.name}" for item in TOOLS],
        setting_sources=[],  # no CLAUDE.md or hooks from the pod's disk
        strict_mcp_config=True,
        max_turns=16,
        include_partial_messages=True,
    )
    prompt = request.text if session.resumed else _prompt(await ctx.ahistory(), request.text)

    spoken = ""
    paragraph_break = False  # text before a tool call and after it are two messages
    final = ""
    failure = ""
    try:
        async for message in query(prompt=prompt, options=options):
            if isinstance(message, StreamEvent):
                event = message.event or {}
                if event.get("type") == "message_start":
                    paragraph_break = bool(spoken.strip())
                    continue
                delta = event.get("delta") or {}
                if event.get("type") != "content_block_delta" or delta.get("type") != "text_delta":
                    continue
                text = delta.get("text") or ""
                if not text:
                    continue
                if paragraph_break and not spoken.endswith("\n\n"):
                    spoken += "\n\n"
                    yield "\n\n"
                paragraph_break = False
                spoken += text
                yield text
            elif isinstance(message, AssistantMessage):
                # Claude Code reports a run it cannot make (a rejected login, a model
                # the account cannot use) as a synthetic assistant message with `error`.
                if getattr(message, "error", None):
                    failure = "".join(
                        b.text for b in message.content if isinstance(b, TextBlock)
                    ).strip() or str(message.error)
            elif isinstance(message, ResultMessage) and not message.is_error:
                final = str(message.result or "").strip()
    except Exception as err:
        raise AgentError(
            f"Claude Code could not run the tutor: {failure or err}",
            code="upstream_error",
            status_code=502,
        ) from err

    if not spoken.strip():
        yield final or "Sorry, I could not put an answer together. Please try asking again."


if __name__ == "__main__":
    import uvicorn

    # Load the corpus while the server starts, so the first question does not wait for it.
    threading.Thread(target=_warm_up, daemon=True).start()
    uvicorn.run(agent_app, host="0.0.0.0", port=8080)
