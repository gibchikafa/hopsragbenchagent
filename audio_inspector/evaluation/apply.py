"""Recreate the audio inspector's evaluation suite in a Hopsworks project.

    export HOPSWORKS_HOST=... HOPSWORKS_PROJECT=... HOPSWORKS_API_KEY=...
    python -m audio_inspector.evaluation.apply            # the library, the suite, its tasks
    python -m audio_inspector.evaluation.apply --publish  # and freeze it, so it can run

The same loader as the other examples', pointed at this directory: the library
(`evaluators.json`), the suite (`suites.json`) and the cases (`tasks/*.jsonl`).
Each case attaches a WAV recording from `tasks/` (the `attachments` column), which the
runner sends to the agent as an audio part, the way the chat panel sends it.

No judge: the agent calls no model, so every reply is a sentence this file can
state in advance, and `contains` and the part checks grade it.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from chinook.evaluation.apply import apply

HERE = Path(__file__).parent


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--publish",
        action="store_true",
        help="freeze the suite, which is what makes it runnable",
    )
    parser.add_argument(
        "--project", default=None, help="project name; HOPSWORKS_PROJECT when omitted"
    )
    parser.add_argument(
        "--new-version",
        action="store_true",
        help="roll edited files into a project that already has the suite",
    )
    args = parser.parse_args()

    if not os.environ.get("HOPSWORKS_API_KEY") and not os.environ.get("REST_ENDPOINT"):
        sys.exit(
            "set HOPSWORKS_HOST, HOPSWORKS_PROJECT and HOPSWORKS_API_KEY, "
            "or run this inside a Hopsworks job"
        )

    import hopsworks

    project = hopsworks.login(project=args.project)
    apply(
        project.get_agent_serving(),
        publish=args.publish,
        directory=HERE,
        new_version=args.new_version,
    )


if __name__ == "__main__":
    main()
