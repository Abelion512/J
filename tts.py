"""
tts.py — TTS through a local Edge TTS gateway (9router).

One shape for the mouth: MP3 bytes through `SynthResult`. Three multilingual
neural voices, no cloud key. Language is detected from the text when not
specified.
"""
from __future__ import annotations

import logging
import os
import re
import time
from dataclasses import dataclass
from typing import Optional

import httpx

log = logging.getLogger("jarvis.tts")

EDGE_TTS_BASE = "http://localhost:20128/v1/audio/speech"

# Three multilingual neural voices JARVIS can be asked to use. Each is a
# gateway model name the caller pastes into the `model` field as-is.
EDGE_VOICES = {
    "en-US-AndrewNeural": "edge-tts/en-US-AndrewNeural",
    "zh-CN-XiaoxiaoNeural": "edge-tts/zh-CN-XiaoxiaoNeural",
    "id-ID-ArdiNeural": "edge-tts/id-ID-ArdiNeural",
}

# Default voice used when no language detection or override takes place.
DEFAULT_VOICE_ID = "en-US-AndrewNeural"

# Characters strongly associated with each language. Used for auto-detection
# when no explicit voice_id is given.
_LANGUAGE_SIGNS: list[tuple[str, str]] = [
    # Chinese: Han characters (CJK Unified Ideographs)
    ("zh-CN-XiaoxiaoNeural", r"\u4e00-\u9fff"),
    # Indonesian/Malay: Latin script with specific common words
    # Detected by common Indonesian words / absence of Latin-1 supplemental
    ("id-ID-ArdiNeural", "Indonesia"),
]


def detect_language(text: str) -> str:
    """Detect the language of `text` and return the matching voice_id key.

    Falls back to DEFAULT_VOICE_ID (English) when detection is inconclusive.
    """
    if not text:
        return DEFAULT_VOICE_ID

    # 1. Chinese: presence of Han characters (CJK Unified Ideographs)
    if re.search(r"[一-鿿]", text):
        return "zh-CN-XiaoxiaoNeural"

    # 2. Indonesian: common Indonesian words (case-insensitive)
    lower = text.lower()
    indonesian_signals = [
        "saya", "kami", "anda", "bahwa", "dengan", "untuk", "yang",
        "adalah", "dapat", "tidak", "ini", "itu", "dan", "atau",
        "dari", "ke", "pada", "dalam", "secara", "telah", "akan",
        "jika", "ketika", "meski", "walaupun", "agar", "supaya",
        "bapak", "presiden", "indonesia", "emas", "2045",
        "prabowo", "subianto", "merdeka", "negeri", "bangsa",
        "bersama", "membenahi", "siap", "menjadi", "agama",
    ]
    # Require at least 2 Indonesian signals to avoid false positives
    # from short English text that happens to contain "and"/"the" etc.
    hits = sum(1 for w in indonesian_signals if w in lower)
    if hits >= 2:
        return "id-ID-ArdiNeural"

    # 3. Default to English for everything else
    return DEFAULT_VOICE_ID


@dataclass
class SynthResult:
    audio: bytes
    first_byte_sec: float
    total_sec: float


async def synthesize_chunk(
    text: str,
    *,
    voice_id: Optional[str] = None,
    client: Optional[httpx.AsyncClient] = None,
    timeout: float = 15.0,
) -> Optional[SynthResult]:
    """One sentence chunk through the local Edge TTS gateway.

    `voice_id` names the neural voice by its short key (the three in
    `EDGE_VOICES`, or any other `edge-tts/<name>` the gateway accepts).
    When omitted, the language is auto-detected from `text` using
    `detect_language()`.

    The gateway token is read from `JARVIS_EDGE_TTS_TOKEN` if present and
    nonempty, otherwise the request is sent with no Authorization header.
    """
    text = (text or "").strip()
    if not text:
        return None

    # Resolve voice: explicit override > auto-detect > default
    vid = voice_id
    if vid is None:
        vid = detect_language(text)

    model = EDGE_VOICES.get(vid, vid if vid.startswith("edge-tts/") else f"edge-tts/{vid}")
    return await _edge_synthesize(text, model=model, client=client, timeout=timeout)


async def _edge_synthesize(
    text: str,
    *,
    model: str,
    client: Optional[httpx.AsyncClient] = None,
    timeout: float = 15.0,
) -> Optional[SynthResult]:
    own = client is None
    client = client or httpx.AsyncClient(timeout=timeout)
    t0 = time.monotonic()
    first: Optional[float] = None
    buf = bytearray()
    headers: dict[str, str] = {"Content-Type": "application/json"}
    edge_token = os.getenv("JARVIS_EDGE_TTS_TOKEN", "").strip()
    if edge_token:
        headers["Authorization"] = f"Bearer {edge_token}"
    try:
        async with client.stream(
            "POST", EDGE_TTS_BASE,
            headers=headers,
            json={"model": model, "input": text},
            timeout=timeout,
        ) as resp:
            if resp.status_code != 200:
                log.error(f"Edge TTS {resp.status_code} for {text[:40]!r}")
                return None
            async for part in resp.aiter_bytes():
                if first is None:
                    first = time.monotonic() - t0
                buf.extend(part)
    except (httpx.HTTPError, OSError) as e:
        log.error(f"Edge TTS error: {e}")
        return None
    finally:
        if own:
            try:
                await client.aclose()
            except Exception as e:
                log.debug(f"TTS client close failed: {e}")
    if not buf:
        return None
    return SynthResult(bytes(buf), first if first is not None else 0.0, time.monotonic() - t0)
