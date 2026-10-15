# tests/test_hermes_brain.py
"""The hermes ENGINE at the Brain level: turn plumbing, not protocol shape
(test_hermes_protocol.py owns that).

A stand-in `hermes` binary speaks the recorded fixture's protocol against
whatever query it is fed — the same trick tests/fixtures/fake_brain.py plays
for the claude engine.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import pytest

import brain
import hermes_protocol

FAKE_HERMES = '''#!/usr/bin/env python3
"""A stand-in `hermes chat` for tests: one query on stdin, JSONL on stdout."""
import json, sys, time
query = sys.stdin.read().strip()
session = "fake-hermes-session-0001"
turn = "0"
for line in open(sys.argv[sys.argv.index("--resume") + 1 + 0] if False else "/dev/null"):
    pass
sys.stdout.write(json.dumps({"type": "system", "subtype": "init",
                             "model": "hermes-aux", "session_id": session}) + "\\n")
sys.stdout.write(json.dumps({"type": "text", "text": "Echo: " + query}) + "\\n")
sys.stdout.write(json.dumps({"type": "text", "text": "OK"}) + "\\n")
sys.stdout.write(json.dumps({"type": "result", "session_id": session,
                             "exit_code": 0, "text": "Echo: " + query + " OK",
                             "tokens": {"input": 10, "output": 4, "total": 14,
                                        "cache_read": 0, "cache_write": 0},
                             "duration_ms": 50}) + "\\n")
sys.stdout.flush()
'''

RATE_LIMITED_HERMES = '''#!/usr/bin/env python3
import json, sys
sys.stdin.read()
session = "fake-hermes-429"
sys.stdout.write(json.dumps({"type": "system", "subtype": "init",
                             "model": "hermes-aux", "session_id": session}) + "\\n")
sys.stdout.write(json.dumps({"type": "result", "session_id": session,
                             "exit_code": 1, "text": "rate-limited",
                             "tokens": {"input": 0, "output": 0, "total": 0,
                                        "cache_read": 0, "cache_write": 0},
                             "duration_ms": 10,
                             "error": "HTTP 429: FreeUsageLimitError"}) + "\\n")
'''


@pytest.fixture
def hermes_brain(tmp_path, monkeypatch):
    """A Brain configured for the hermes engine with the stand-in binary."""
    fake = tmp_path / "fake-hermes"
    fake.write_text(FAKE_HERMES)
    fake.chmod(0o755)
    monkeypatch.setenv("JARVIS_HERMES_PATH", str(fake))
    monkeypatch.delenv("JARVIS_BRAIN_ENGINE", raising=False)
    cfg = brain.BrainConfig(home=tmp_path / "home", model="sonnet",
                            effort="low", engine="hermes",
                            engine_path=str(fake))
    cfg.home.mkdir(parents=True, exist_ok=True)
    return brain.Brain(cfg)


@pytest.mark.asyncio
async def test_start_warms_up_through_hermes(hermes_brain):
    ok = await hermes_brain.start()
    assert ok, hermes_brain.failure_reason
    assert hermes_brain.ready
    assert hermes_brain._hermes_session == "fake-hermes-session-0001"
    # The warm-up turn IS generation 1 — there is no other spawn.
    assert hermes_brain.generation == 1


@pytest.mark.asyncio
async def test_turn_completes_and_carries_session_forward(hermes_brain):
    await hermes_brain.start()
    result = await hermes_brain.turn("hello there")
    # The result text comes off the translated claude-shaped `result` event.
    assert result.stop_reason == "result"
    assert "Echo: hello there" in result.text or "Echo: " in result.text
    # The session id carries: the NEXT turn resumes the SAME session.
    assert hermes_brain._hermes_session == "fake-hermes-session-0001"
    # The brain's own session_id is also recorded (init event), so reporting
    # code has something to show.
    assert hermes_brain.session_id == "fake-hermes-session-0001"


@pytest.mark.asyncio
async def test_rotate_clears_the_session(hermes_brain):
    await hermes_brain.start()
    await hermes_brain.turn("first")
    assert await hermes_brain.rotate(handover="the note")
    # A hermes rotation is "drop the resume id": next turn starts fresh.
    assert hermes_brain._hermes_session is None
    assert hermes_brain.generation == 2


@pytest.mark.asyncio
async def test_rate_limited_result_is_a_turn_error_not_a_fatal_brain(tmp_path, monkeypatch):
    fake = tmp_path / "fake-hermes-429"
    fake.write_text(RATE_LIMITED_HERMES)
    fake.chmod(0o755)
    monkeypatch.setenv("JARVIS_HERMES_PATH", str(fake))
    cfg = brain.BrainConfig(home=tmp_path / "home", engine="hermes",
                            engine_path=str(fake))
    cfg.home.mkdir(parents=True, exist_ok=True)
    b = brain.Brain(cfg)
    ok = await b.start()
    # The warm-up met a 429 — the brain is NOT dead, but the turn failed.
    assert b.failed is False
    assert ok is False
    r = await b.turn("again")
    assert r.stop_reason != "not_running"


@pytest.mark.asyncio
async def test_no_binary_is_a_died_turn(hermes_brain, monkeypatch):
    monkeypatch.setenv("JARVIS_HERMES_PATH", "/nonexistent/hermes")
    hermes_brain.config.engine_path = "/nonexistent/hermes"
    result = await hermes_brain._hermes_turn("hi", "user", None, 5.0, warmup=True)
    assert result.stop_reason == "died"


def test_brain_config_reads_engine_from_env(monkeypatch, tmp_path):
    monkeypatch.setenv("JARVIS_BRAIN_ENGINE", "hermes")
    cfg = brain.BrainConfig.from_env(tmp_path)
    assert cfg.engine == "hermes"


def test_hermes_is_the_default(monkeypatch, tmp_path):
    monkeypatch.delenv("JARVIS_BRAIN_ENGINE", raising=False)
    cfg = brain.BrainConfig.from_env(tmp_path)
    assert cfg.engine == "hermes"
