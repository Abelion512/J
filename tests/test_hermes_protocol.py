# tests/test_hermes_protocol.py
"""The hermes engine: translating Hermes' stream-json into the claude-shaped
events the rest of JARVIS consumes, and building the commands that speak it.
"""
from __future__ import annotations

import json
from pathlib import Path

import hermes_protocol
import stream_parser

FIXTURES = Path(__file__).parent / "fixtures"


def _load(name: str) -> list[dict]:
    return [json.loads(l) for l in (FIXTURES / name).read_text().splitlines()
            if l.strip()]


# ── engine selection ──────────────────────────────────────────────────
def test_engine_from_env_defaults_to_hermes(monkeypatch):
    monkeypatch.delenv("JARVIS_BRAIN_ENGINE", raising=False)
    assert hermes_protocol.engine_from_env() == "hermes"


def test_engine_from_env_hermes(monkeypatch):
    monkeypatch.setenv("JARVIS_BRAIN_ENGINE", "hermes")
    assert hermes_protocol.engine_from_env() == "hermes"


def test_engine_from_env_typo_means_hermes(monkeypatch):
    # A typo must not silently change the engine — the default is the
    # engine every existing fixture speaks (hermes).
    monkeypatch.setenv("JARVIS_BRAIN_ENGINE", "Hermes  ")
    assert hermes_protocol.engine_from_env() == "hermes"
    monkeypatch.setenv("JARVIS_BRAIN_ENGINE", "hermess")
    assert hermes_protocol.engine_from_env() == "hermes"


# ── command builders ──────────────────────────────────────────────────
def test_brain_command_shape():
    cmd = hermes_protocol.brain_command("/usr/bin/hermes", model="gpt-4o-mini",
                                        resume_session="s-1",
                                        working_dir="/home/x", effort="low")
    assert cmd[:8] == ["/usr/bin/hermes", "chat", "--query-file", "-",
                       "--oneshot", "--format", "stream-json",
                       "--no-restore-cwd"]
    assert "--in" in cmd and cmd[cmd.index("--in") + 1] == "/home/x"
    assert "--resume" in cmd and cmd[cmd.index("--resume") + 1] == "s-1"
    assert "--reasoning" in cmd and cmd[cmd.index("--reasoning") + 1] == "low"
    # A model that is not the claude default's alias is passed through.
    assert "--model" in cmd and cmd[cmd.index("--model") + 1] == "gpt-4o-mini"


def test_brain_command_sonnet_means_no_model_flag():
    # `sonnet` is the CLAUDE engine's default and names nothing on Hermes;
    # passing it would be a flag that looks right and means nothing.
    cmd = hermes_protocol.brain_command("hermes", model="sonnet")
    assert "--model" not in cmd


def test_run_command_yolo():
    cmd = hermes_protocol.run_command("hermes", skip_permissions=True)
    assert "--yolo" in cmd
    plain = hermes_protocol.run_command("hermes", skip_permissions=False)
    assert "--yolo" not in plain


# ── event translating ─────────────────────────────────────────────────
def test_hot_fixture_translates_claude_shaped():
    events = _load("hermes_ok.jsonl")
    shaped = [hermes_protocol.event_to_claude(e) for e in events]
    kinds = [e.get("type") for e in shaped]
    # system/init stays, text becomes the claude stream_event shape, result
    # is rewritten into the claude result envelope.
    assert kinds[0] == "system" and shaped[0]["subtype"] == "init"
    assert kinds[1:3] == ["stream_event", "stream_event"]
    assert kinds[3] == "result"

    init = shaped[0]
    assert init["session_id"] == "20261010_205433_3580df"
    assert init["model"] == "hermes-aux"
    # claude-side readers index this event for tools/mcp_servers; hermes
    # reports neither, and absence-of-list is the same absence the claude
    # engine produces without --mcp-config.
    assert init["tools"] == [] and init["mcp_servers"] == []

    delta = shaped[1]["event"]
    assert delta["type"] == "content_block_delta"
    assert delta["delta"]["type"] == "text_delta"
    assert delta["delta"]["text"] == "Echo: "


def test_result_envelope_feeds_extract_result_metrics():
    events = _load("hermes_ok.jsonl")
    shaped = [hermes_protocol.event_to_claude(e) for e in events]
    result = [e for e in shaped if e.get("type") == "result"][0]
    # The claude shape carries the terminal text in `result`, success in
    # subtype, and the token block translated into claude's usage keys.
    assert result["is_error"] is False
    assert result["result"] == "Echo: OK"
    assert result["usage"]["input_tokens"] == 12
    assert result["usage"]["cache_read_input_tokens"] == 900
    assert result["usage"]["cache_creation_input_tokens"] == 100

    m = stream_parser.extract_result_metrics(result)
    assert m["input_tokens"] == 12
    assert m["output_tokens"] == 3
    assert m["cache_read_tokens"] == 900
    assert m["cache_creation_tokens"] == 100
    assert m["result_text"] == "Echo: OK"
    assert m["is_error"] is False


def test_error_result_is_a_claude_error():
    events = _load("hermes_rate_limited.jsonl")
    shaped = [hermes_protocol.event_to_claude(e) for e in events]
    result = [e for e in shaped if e.get("type") == "result"][0]
    assert result["is_error"] is True
    assert result["subtype"] == "error"
    assert "429" in result["error"]
    m = stream_parser.extract_result_metrics(result)
    assert m["is_error"] is True
    assert "rate-limited" in m["result_text"]


def test_unknown_and_tool_events_pass_through():
    passthroughs = [
        {"type": "tool_use", "name": "browser", "input": {"url": "x"}},
        {"type": "tool_result", "name": "browser", "output": "ok",
         "is_error": False},
        {"type": "something-new", "junk": 1},
    ]
    for e in passthroughs:
        assert hermes_protocol.event_to_claude(e) is e


def test_last_session_id():
    events = _load("hermes_ok.jsonl")
    shaped = [hermes_protocol.event_to_claude(e) for e in events]
    assert hermes_protocol.last_session_id(shaped) == "20261010_205433_3580df"
    assert hermes_protocol.last_session_id([{"type": "text"}]) is None
