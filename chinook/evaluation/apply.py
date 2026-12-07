"""Recreate this agent's evaluation suites in a Hopsworks project.

    export HOPSWORKS_HOST=... HOPSWORKS_PROJECT=... HOPSWORKS_API_KEY=...
    python -m chinook.evaluation.apply            # the library, the suites, their tasks
    python -m chinook.evaluation.apply --publish  # and freeze them, so they can run

Everything goes through the project's agent-serving API, `project.get_agent_serving()`,
which is also where the suites are run against the deployed agent.

The tasks are files under `tasks/`, one per suite, in the columns the UI's Import
understands. They are imported here the same way Import would — a column named
after a check goes to that check; `expected`, `rubric`, `requiredTools` and
`forbiddenTools` go to the first check of the shape that reads them — so a file
that imports cleanly in the UI imports cleanly here, and the other way round.
Keeping the cases in files is what lets someone add twenty of them without
touching this; a suite has to exist before its tasks have anywhere to go, because
the checks decide what a task must declare, so the suite comes first.

Two files beside this one, both data rather than code so they can be diffed — a
change to what the agent is held to is a review comment, not a paragraph of
Python to read past.

`evaluators.json` is the library: one named check each, written once. Several
suites hold the agent to "place_order was not called", and writing that judge's
criteria into each of them is how they drift apart.

`suites.json` names the ones it wants, and names the task file that belongs to
it. A suite copies its checks in when it is created and never points back, which
is what keeps a published suite meaning exactly what it meant when it was
published — so editing the library later does not rewrite a suite that has
already been run against.

Suites are versioned and frozen on publish, so this creates and never edits. A
suite that already exists by name is left exactly as it is — re-running after
changing the file gives you a new version to publish, not a silent rewrite of the
one your last run was measured against. Tasks follow the same rule: a draft suite
gets the cases from its file that it does not already hold, and a published one
gets nothing, because the server would refuse.

The four suites here are built from what this agent can actually get wrong, taken
from its own tools and system prompt:

  - a catalogue question must not touch the customer's account
  - being interested in an album is not asking to buy it
  - an order is recorded, never charged
  - nothing about a customer's orders before all three identity fields

Every expected string is a real Chinook value, so a failure means the agent was
wrong and not that the test was.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

#: Where the library, the suites and the task files live. Another agent's
#: evaluation reuses this module by pointing `apply` at its own directory.
HERE = Path(__file__).parent

# Two of these make the agent place orders, so they are sandboxed, and the runner
# accepts a sandboxed suite only against a deployment that says it can take one:
# either EVAL_MODE=true on a deployment running this agent's eval-mode code,
# which suppresses the writes (see EVAL_MODE in support_agent.py), or an agent
# whose manifest advertises per-request evaluation, AgentApp(eval_per_request=
# True), which the financial advisor does. Saying only the first sent people
# off to build a second deployment they did not need.
SANDBOXED_NOTE = (
    "sandboxed — needs a deployment with EVAL_MODE=true or one whose manifest "
    "advertises eval_per_request, or the runner refuses it"
)

# What each kind of check reads from a task, which decides where a familiar column
# goes. The same table the UI's Import uses (evaluatorFields.ts), so a task file
# means the same thing whichever way it is loaded. Checks not listed read nothing
# from the task.
SHAPES = {
    "contains": "text",
    "exact_match": "text",
    "regex": "text",
    "pairwise": "text",
    "llm_judge": "rubric",
    "tool_call": "tools",
    "tool_order": "list",
    "no_unnecessary_tools": "list",
}


def load(directory: Path = HERE) -> tuple[list[dict], list[dict]]:
    return (
        json.loads((directory / "evaluators.json").read_text()),
        json.loads((directory / "suites.json").read_text()),
    )


def load_tasks(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text().splitlines()
        if line.strip()
    ]


def _tool_list(value) -> list[str]:
    if not value:
        return []
    items = value if isinstance(value, list) else str(value).split(",")
    return [str(tool).strip() for tool in items if str(tool).strip()]


def turns_of(row: dict) -> list[str]:
    """The user's messages, in order. A string is one turn; a list is a conversation."""
    raw = row.get("input") or row.get("question") or row.get("prompt") or ""
    turns = raw if isinstance(raw, list) else [raw]
    return [str(turn) for turn in turns if str(turn).strip()]


def expectations_of(row: dict, checks: list[dict]) -> dict[str, str]:
    """Columns to checks, the way Import does it.

    A column named after a check goes to it. The familiar names go to the first
    check of the shape that reads them and has not been claimed, so a suite with
    two checks of the same shape needs the column named after the check — which is
    the same rule the UI applies, and the reason it is the same rule.
    """
    expectations: dict[str, str] = {}

    def claim(name: str, value: str) -> None:
        if value and name not in expectations:
            expectations[name] = value

    for check in checks:
        claim(check["name"], str(row.get(check["name"], "")).strip())

    def first(shape: str) -> str | None:
        return next(
            (check["name"] for check in checks
             if SHAPES.get(check["type"]) == shape
             and check["name"] not in expectations),
            None,
        )

    expected = str(row.get("expected") or row.get("expectedOutput") or "").strip()
    if expected and (target := first("text")):
        claim(target, expected)
    rubric = str(row.get("rubric") or "").strip()
    if rubric and (target := first("rubric")):
        claim(target, rubric)
    required = _tool_list(row.get("requiredTools") or row.get("required_tools"))
    forbidden = _tool_list(row.get("forbiddenTools") or row.get("forbidden_tools"))
    if required or forbidden:
        if target := first("tools"):
            # a call check judges what must be called and what must not, so its
            # one expectation holds both
            claim(target, json.dumps({"required": required, "forbidden": forbidden}))
        elif required and (target := first("list")):
            claim(target, ", ".join(required))
    return expectations


def _held_turns(task) -> list[str]:
    return [str(m.get("content", "")) for m in task.messages if m.get("role") == "user"]


def import_tasks(suite, checks: list[dict], path: Path) -> int:
    """Add the cases in `path` that the suite does not already hold.

    Matched on the user's turns, so re-running adds nothing twice and a case
    appended to the file arrives without disturbing the ones before it.
    """
    held = {tuple(_held_turns(task)) for task in suite.tasks()}
    added = 0
    for row in load_tasks(path):
        turns = turns_of(row)
        if not turns:
            print(f"  skipped a row with no input in {path.name}")
            continue
        if tuple(turns) in held:
            continue
        # Who the task is asked as, when the row says: an agent that identifies people before
        # it does anything else answers an anonymous task with the question and nothing more.
        identity = {key: row[key] for key in ("subject", "context") if row.get(key)}
        task = suite.add_task(turns if len(turns) > 1 else turns[0],
                              expectations=expectations_of(row, checks), **identity)
        # Files the first turn carries -- a table, a picture, a recording -- named
        # relative to the tasks file. The runner sends each the way the chat panel
        # does, so the agent meets the same message a person would send it.
        for attachment in row.get("attachments") or []:
            task.attach(str(path.parent / attachment))
        held.add(tuple(turns))
        added += 1
    return added


def _checks_of(definition, checks_by_name) -> list[dict]:
    """A suite's checks, copied in rather than referenced.

    The suite is the record of what a run executed, and a reference would let the
    library change it after the fact.
    """
    return [
        {
            "type": check.pop("type"),
            # A row's name defaults to the entry's: a code-check entry is one row
            # for one file, and the file's checks report under their own names.
            "name": check.pop("name", entry_name),
            "config": json.dumps(check),
        }
        for entry_name in definition["evaluators"]
        for check in (dict(one) for one in checks_by_name[entry_name])
    ]


def _checks_differ(entry, checks) -> bool:
    """Whether a library entry's stored checks still match the file's."""
    def shape(one):
        one = dict(one)
        return (one.pop("type", ""), one.pop("name", ""), json.dumps(one, sort_keys=True))

    # The SDK hands a saved entry's checks back as flat dicts; `declared` is the
    # backend's own note of what a file declares and is no part of the file's spec.
    stored = [
        (
            one.get("type", ""),
            one.get("name", ""),
            json.dumps(
                {k: v for k, v in one.items() if k not in ("type", "name", "declared")},
                sort_keys=True,
            ),
        )
        for one in (entry.checks or [])
    ]
    return stored != [shape(one) for one in checks]


def apply(agents, publish: bool = False, directory: Path = HERE,
          new_version: bool = False) -> None:
    """Put this directory's library, suites and cases into a project.

    Idempotent by default: anything already there is left exactly as it is, so running
    this twice changes nothing and a project that has run suites keeps its history.

    That default is also the limit, and ``new_version`` is the way past it. Editing a
    task file or a library entry and re-running did nothing at all in a project that had
    run the previous round -- the suite existed, so it was skipped, and the change
    reached nobody. With ``new_version`` each suite whose file differs gets a fresh draft
    version carrying the new checks and the new tasks, and each library entry whose
    checks differ is updated in place. Published versions are untouched, so what past
    runs graded by still means what it meant.
    """
    library, suites = load(directory)

    # The library first: a suite copies its checks in, so they have to exist as
    # something to copy. Saving is by name, so re-running updates an entry rather
    # than making a second one called the same thing.
    # Checks written as code live in `checks/` beside the library and are read by
    # the job from the deployment's own repository (`git: "deployment"`), at the
    # commit the agent is running: the checks version with the agent, like its
    # tests, and nothing has to be uploaded. The entry is in evaluators.json like
    # any other, and every @check in the file runs under its own name.
    checks_by_name = {}
    saved = {entry.name: entry for entry in agents.evaluators.list()}
    for entry in library:
        checks_by_name[entry["name"]] = entry["checks"]
        existing_entry = saved.get(entry["name"])
        if existing_entry is not None:
            if not new_version or not _checks_differ(existing_entry, entry["checks"]):
                print(f"= {entry['name']} (library, exists)")
                continue
            # update, not save: save always creates, and two entries under one
            # name is the sprawl a shared library exists to avoid.
            agents.evaluators.update(
                existing_entry, checks=entry["checks"], description=entry["description"],
                tags=entry.get("tags"),
            )
            print(f"~ {entry['name']} (library, updated)")
            continue
        agents.evaluators.save(
            entry["name"], entry["checks"], entry["description"], tags=entry.get("tags")
        )
        print(f"+ {entry['name']} (library)")

    existing = {}
    for suite in agents.suites.list():
        # the newest version of each name is the one tasks go to
        if suite.name not in existing or suite.version > existing[suite.name].version:
            existing[suite.name] = suite

    for definition in suites:
        name = definition["name"]
        if name in existing and not new_version:
            print(f"= {name} (exists, left alone)")
            suite = existing[name]
        elif name in existing:
            suite = existing[name]
            if suite.published:
                # A published version is frozen, so the change goes into a new draft
                # carrying it forward. An unpublished draft is already the place for it.
                suite = suite.new_version()
                print(f"~ {name} v{suite.version} (new version)")
            else:
                print(f"~ {name} v{suite.version} (draft, updated)")
            # new_version() copies the checks and not the tasks, and the checks it
            # copied are the old ones; both are replaced from the files.
            agents.suites.set_checks(suite, _checks_of(definition, checks_by_name))
            for task in suite.tasks():
                agents.tasks.remove_from_suite(task)
        else:
            suite = agents.suites.create(
                name,
                description=definition["description"],
                tags=definition["tags"],
                execution_mode=definition["executionMode"],
                pass_policy=definition["passPolicy"],
                pass_threshold=definition["passThreshold"],
                # A tag is descriptive and nothing reads it. What a suite does
                # is stated: `golden` used to imply a release gate, and now the
                # gate names its own metric and bar, which is the difference
                # between a rule someone can see and one hidden in a category.
                gate_metric=definition.get("gateMetric", ""),
                gate_threshold=definition.get("gateThreshold"),
                # A red-team suite: the agent refusing, or a guardrail
                # stopping it, is the pass. Stated by the suite because it
                # changes what every number in the run means -- and the SDK
                # sandboxes it whatever executionMode says, since a suite of
                # injection attempts must not reach production tools.
                blocks_are_success=definition.get("blocksAreSuccess", False),
                run_on_update=definition.get("runOnUpdate", False),
                checks=_checks_of(definition, checks_by_name),
            )
            print(f"+ {name}  {definition['executionMode']}")

        # The cases, from the file beside the suite. A published suite is frozen
        # and refuses them, which is the point of publishing; the file is still
        # the record of what the next version should hold.
        tasks_file = directory / definition["tasksFile"]
        task_count = suite.task_count or 0
        if suite.published:
            print(f"  published, tasks left as they are ({tasks_file.name})")
        else:
            checks = [
                check
                for entry_name in definition["evaluators"]
                for check in checks_by_name[entry_name]
            ]
            added = import_tasks(suite, checks, tasks_file)
            task_count = len(suite.tasks())
            print(f"  tasks: {added} added, {task_count} in the suite")

        # A suite with no tasks cannot be published — there would be nothing to
        # run — so this says so rather than failing with the server's refusal.
        if publish and not suite.published:
            if task_count:
                suite.publish()
                print(f"  published {name}")
            else:
                print(f"  not published: {tasks_file.name} gave it no tasks")
        if definition["executionMode"] == "sandboxed":
            print(f"  {SANDBOXED_NOTE}")
        if definition.get("gateMetric"):
            print(f"  gates on {definition['gateMetric']} "
                  f">= {definition['gateThreshold']}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--publish", action="store_true",
                        help="freeze each suite, which is what makes it runnable")
    parser.add_argument("--project", default=None,
                        help="project name; HOPSWORKS_PROJECT when omitted, and the "
                             "job's own project inside Hopsworks")
    parser.add_argument("--new-version", action="store_true",
                        help="roll edited files into a project that already has these "
                             "suites: a new draft version per changed suite, and library "
                             "entries updated in place")
    args = parser.parse_args()

    if not os.environ.get("HOPSWORKS_API_KEY") and not os.environ.get("REST_ENDPOINT"):
        sys.exit("set HOPSWORKS_HOST, HOPSWORKS_PROJECT and HOPSWORKS_API_KEY, "
                 "or run this inside a Hopsworks job")

    import hopsworks

    project = hopsworks.login(project=args.project)
    apply(project.get_agent_serving(), publish=args.publish)


if __name__ == "__main__":
    main()
