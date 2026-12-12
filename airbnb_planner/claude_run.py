"""One Claude Agent SDK run, as the three agents of this example make it.

Each agent is a Claude Code session with every built-in tool switched off and
nothing read from the pod's own Claude settings: it gets the MCP servers its
file names and no others. What differs between the agents is the prompt, the
servers and the tools allowed, so the rest is here.

The runtime is the Claude Code CLI bundled with `claude-agent-sdk`. It signs in
with `ANTHROPIC_API_KEY`, or with the Claude Code login the deployment form
connects (`CLAUDE_CODE_OAUTH_TOKEN`).
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING, Any

from claude_agent_sdk import (
    AssistantMessage,
    ClaudeAgentOptions,
    ResultMessage,
    StreamEvent,
    TextBlock,
    ToolResultBlock,
    ToolUseBlock,
    UserMessage,
    query,
)
from hopsworks_agents.protocol import AgentError


if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable

#: An alias the bundled Claude Code resolves, rather than a model id it may predate.
MODEL = os.environ.get("AIRBNB_PLANNER_MODEL", "sonnet")


def options(
    system_prompt: str,
    mcp_servers: dict[str, Any],
    allowed_tools: list[str],
    max_turns: int = 8,
) -> ClaudeAgentOptions:
    """The options of a run that may use the given MCP tools and nothing else."""
    return ClaudeAgentOptions(
        system_prompt=system_prompt,
        model=MODEL,
        # no Bash, Read or Edit, and nothing from the pod's own Claude settings
        tools=[],
        setting_sources=[],
        mcp_servers=mcp_servers,
        allowed_tools=allowed_tools,
        strict_mcp_config=True,
        max_turns=max_turns,
        include_partial_messages=True,
    )


def with_history(ctx, request) -> str:
    """This turn's message after the turns before it: every run is a new session for the SDK."""
    lines = []
    for turn in ctx.history:
        content = str(turn.get("content") or "").strip()
        if content:
            lines.append(f"{'user' if turn.get('role') == 'user' else 'assistant'}: {content}")
    if not lines:
        return request.text
    return "Conversation so far:\n" + "\n".join(lines) + f"\n\nuser: {request.text}"


def _text_of(blocks: Any) -> str:
    if isinstance(blocks, str):
        return blocks
    return "".join(block.text for block in blocks or () if isinstance(block, TextBlock))


def _plain(tool: str, _args: dict[str, Any]) -> tuple[str, str]:
    """A tool call as a progress chip: `mcp__weather__get_forecast` reads `get_forecast`."""
    return tool.rsplit("__", 1)[-1], ""


async def run(
    ctx,
    prompt: str,
    opts: ClaudeAgentOptions,
    who: str,
    chip: Callable[[str, dict[str, Any]], tuple[str, str]] = _plain,
) -> AsyncIterator[str]:
    """Run Claude on the prompt, yielding its text as it comes.

    Every tool call shows as a progress chip, named and described by `chip`.
    When nothing streamed, the run's final text is yielded once at the end.

    Raises:
        AgentError: Claude Code could not run, with its own account of why.
    """
    streamed = False
    final = failure = ""
    chips: dict[str, str] = {}
    try:
        async for message in query(prompt=prompt, options=opts):
            if isinstance(message, StreamEvent):
                event = message.event or {}
                delta = event.get("delta") or {}
                if event.get("type") == "content_block_delta" and delta.get("type") == "text_delta":
                    text = delta.get("text") or ""
                    if text:
                        streamed = True
                        yield text
            elif isinstance(message, AssistantMessage):
                if getattr(message, "error", None):
                    # Claude Code's own account of why the run is failing
                    failure = _text_of(message.content).strip() or str(message.error)
                for block in message.content:
                    if isinstance(block, ToolUseBlock):
                        name, said = chip(block.name, block.input or {})
                        await ctx.emit_event(
                            name, status="running", message=said[:200] or None, event_id=block.id
                        )
                        # the chip closes under the name it opened with
                        chips[block.id] = name
            elif isinstance(message, UserMessage) and isinstance(message.content, list):
                for block in message.content:
                    if isinstance(block, ToolResultBlock):
                        await ctx.emit_event(
                            chips.get(block.tool_use_id, "tool"),
                            status="done",
                            event_id=block.tool_use_id,
                        )
            elif isinstance(message, ResultMessage) and not message.is_error:
                final = str(message.result or "").strip()
    except Exception as err:
        raise AgentError(
            f"Claude Code could not run the {who}: {failure or err}",
            code="upstream_error",
            status_code=502,
        ) from err
    if not streamed and final:
        yield final
