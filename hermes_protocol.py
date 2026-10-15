"""The Hermes engine: run Nous Research's `hermes` CLI where `claude` stood.

`JARVIS_BRAIN_ENGINE=hermes` selects this everywhere the orchestration used
to name the brain's *executable*: `brain.py` for the voice path and
`run_executor.py` for every spawned run. One environment variable restarts
JARVIS on a different brain.

The command shapes here were measured against Hermes Agent v0.21.6
(`hermes chat --query-file - --oneshot --format stream-json`, now emitted by
`hermes_cli/stream_json.py` and verified live on this machine). The protocol
carries:

    {"type": "system", "subtype": "init", "model": ..., "session_id": ...}
    {"type": "text", "text": ...}                    # one per streamed delta
    {"type": "tool_use", "name": ..., "input": ...}  # tool started
    {"type": "tool_result", "name": ..., "output": ..., "is_error": ...}
    {"type": "result", "text": ..., "tokens": {"input": .., "output": ..,
                                               "cache_read": .., "cache_write": ..},
     "duration_ms": ..., "exit_code": ..., "error": ...}   # terminal, once

`event_to_claude` translates every event above into the *claude-shaped*
event the rest of JARVIS already consumes — `stream_parser.py`'s
`event_kind` / `extract_result_metrics`, `brain.py`'s `_handle`. Tool_use
passes through untouched (the downstream only wants what it already
carries).

The daemon that normally holds the turn state does not exist here — the
claude engine is ONE process per conversation while hers is one process per
QUERY. So the brain spawns a `hermes chat` per turn and carries
`--resume <session_id>` forward; `hermes_protocol.last_session_id` keeps
that thread. Consequences:

  * working context carries **forward** (Hermes resumes the same session),
    but a turn BUILDS on state only via what the resume carries.
  * rotation is trivially cheap — a new hermes process IS the new
    generation; `--resume` is simply dropped.

`mcp_config` is deliberately absent from the command: the tool surface
(`mcp__jarvis__*` from `jarvis_mcp.py`, plus the user's connections.json
servers reached through /internal/tool) is a JARVIS-side dependency, not a
Hermes-side one. With the claude engine, `--mcp-config` pointed the CLI at
those same servers; Hermes runs its own MCP call separately, and the brain
does not replay it here.
"""

from __future__ import annotations

import re
import shlex
from pathlib import Path
from typing import Optional

DEFAULT_HERMES_PATH = "hermes"
DEFAULT_SESSION_ID = "unknown"

HERMES_ENGINE = "hermes"
CLAUDE_ENGINE = "claude"


def engine_from_env(default: str = HERMES_ENGINE) -> str:
    """`hermes` or `claude`, read out of the environment.

    One name for every caller — `brain.py`, `run_executor.py`, and any
    preflight. Anything else means `hermes`: the default stays the engine
    every existing test spins a fixture for, and a typo in the env var must
    not silently mute JARVIS.
    """
    import os
    raw = (os.getenv("JARVIS_BRAIN_ENGINE") or "").strip().lower()
    return HERMES_ENGINE if raw == HERMES_ENGINE else default


def engine_executable() -> Optional[str]:
    """The `hermes` binary, if there is one on this machine.

    `shutil.which` first — as `brain.py` does for `claude` — then the install
    directory Hermes' installer writes on this setup
    (`~/.hermes/hermes-agent/.hermes/bin/hermes`). None means "not installed"
    and every caller treats it exactly like a spawn failure.
    """
    import os, shutil
    override = os.getenv("JARVIS_HERMES_PATH")
    if override:
        return override
    found = shutil.which("hermes")
    if found:
        return found
    fallback = Path.home() / ".hermes" / "hermes-agent" / ".hermes" / "bin" / "hermes"
    return str(fallback) if fallback.exists() else None


def brain_command(executable: str,
                  model: Optional[str] = None,
                  resume_session: Optional[str] = None,
                  working_dir: Optional[str] = None,
                  effort: Optional[str] = None,
                  skip_permissions: bool = False) -> list[str]:
    """The argv for ONE turn: one query, streamed as JSONL.

    The turn text is written to stdin after the spawn (`--query-file -`),
    never an argument — a prompt that looks like a flag stays a prompt.
    """
    cmd = shlex.split(executable)
    cmd += ["chat", "--query-file", "-", "--oneshot", "--format", "stream-json",
            "--no-restore-cwd"]
    cmd += ["--in", working_dir] if working_dir else []
    if model and model != "sonnet":
        # `sonnet` is the claude engine's own default and means nothing to
        # Hermes; any other name is passed straight through.
        cmd += ["--model", model]
    if effort:
        cmd += ["--reasoning", effort]
    if resume_session:
        # Same agent session back: the conversation carries turn to turn.
        # `--no-restore-cwd` keeps the cwd JARVIS chose instead of the
        # session's own record. The one-shot's `session_id` restarts equal
        # every turn — the resume takes the context, JARVIS owns the id.
        cmd += ["--resume", resume_session]
    if skip_permissions:
        # The run-pipeline equivalent of --dangerously-skip-permissions.
        cmd += ["--yolo"]
    return cmd


def run_command(executable: str,
                model: Optional[str] = None,
                resume_from: Optional[str] = None,
                skip_permissions: bool = False,
                effort: Optional[str] = None) -> list[str]:
    """The argv for a spawned run — `brain_command` shapes plus `--yolo`.

    Arguments that never existed under the claude engine don't exist here
    either; `run_executor._command` composes the rest exactly as it always
    did, around these.
    """
    return brain_command(executable, model=model, resume_session=resume_from,
                         effort=effort, skip_permissions=skip_permissions)


# ── event translating ─────────────────────────────────────────────────
def event_to_claude(event: dict) -> dict:
    """One Hermes stream-json event, into the claude-shaped event JARVIS reads.

    Unknown events pass through UNTOUCHED — `stream_parser.event_kind` keys
    everything off `type`, and a type it does not know is stored verbatim,
    never interpreted.
    """
    if not isinstance(event, dict):
        return event
    kind = event.get("type")

    # `text` → a claude `stream_event` carrying one text_delta: the exact
    # shape `brain._handle` already streams deltas from, so the voice path
    # never learns the difference.
    if kind == "text":
        return {"type": "stream_event",
                "event": {"type": "content_block_delta", "index": 0,
                          "delta": {"type": "text_delta",
                                    "text": event.get("text") or ""}}}

    if kind == "system" and event.get("subtype") == "init":
        # The claude init carries `tools` and `mcp_servers`; the Hermes
        # one-shot reports neither in this mode, so both stay empty — the
        # same absence the claude engine produces without --mcp-config.
        # `session_id` and `model` carry straight across.
        out = dict(event)
        out.setdefault("tools", [])
        out.setdefault("mcp_servers", [])
        return out

    if kind == "result":
        tokens = event.get("tokens") if isinstance(event.get("tokens"), dict) else {}
        error = str(event["error"]) if event.get("error") else ""
        usage = {"input_tokens": int(tokens.get("input") or 0),
                 "output_tokens": int(tokens.get("output") or 0),
                 "cache_read_input_tokens": int(tokens.get("cache_read") or 0),
                 "cache_creation_input_tokens": int(tokens.get("cache_write") or 0)}
        out = {
            "type": "result",
            # The claude shape reads `subtype`/`is_error` to fail a turn; the
            # Hermes one-shot exposes it through `error`.
            "subtype": "error" if error else "success",
            "is_error": bool(error),
            "session_id": event.get("session_id") or "",
            # The terminal text, where claude's `result` event carries it.
            "result": event.get("text") or "",
            "num_turns": event.get("num_turns", 0),
            "duration_ms": event.get("duration_ms") or 0,
            "total_cost_usd": 0.0,
        }
        if any(usage.values()):
            out["usage"] = usage
        if error:
            out["error"] = error
        return out

    # tool_use / tool_result / anything else: already fine — or unknown and
    # preserved verbatim by the contract above.
    return event


def last_session_id(events: list[dict]) -> Optional[str]:
    """The `session_id` to resume off the events of a turn just finished."""
    for e in reversed(events):
        if isinstance(e, dict) and e.get("session_id"):
            return str(e["session_id"])
    return None
