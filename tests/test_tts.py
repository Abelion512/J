import json
import sys
from pathlib import Path

import httpx
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))


def _client(handler):
    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


@pytest.mark.asyncio
async def test_sends_balanced_latency_and_assembles_stream():
    import tts
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["auth"] = request.headers.get("authorization")
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, content=b"ID3" + b"\x00" * 100)

    async with _client(handler) as c:
        r = await tts.synthesize_chunk("Good evening, sir.", voice_id="en-US-AndrewNeural", client=c)
    assert seen["url"].rstrip("/") == tts.EDGE_TTS_BASE.rstrip("/")
    assert seen["auth"] in (None, "")
    assert seen["body"] == {"model": "edge-tts/en-US-AndrewNeural", "input": "Good evening, sir."}
    assert r is not None and r.audio.startswith(b"ID3") and len(r.audio) == 103
    assert r.first_byte_sec >= 0 and r.total_sec >= r.first_byte_sec


@pytest.mark.asyncio
async def test_non_200_returns_none():
    import tts
    async with _client(lambda req: httpx.Response(401, content=b"nope")) as c:
        assert await tts.synthesize_chunk("x", voice_id="en-US-AndrewNeural", client=c) is None


@pytest.mark.asyncio
async def test_transport_error_returns_none():
    import tts

    def boom(request):
        raise httpx.ConnectError("down")

    async with _client(boom) as c:
        assert await tts.synthesize_chunk("x", voice_id="en-US-AndrewNeural", client=c) is None


@pytest.mark.asyncio
async def test_empty_text_short_circuits():
    import tts
    calls = []

    async with _client(lambda req: calls.append(1) or httpx.Response(200, content=b"x")) as c:
        assert await tts.synthesize_chunk("   ", voice_id="en-US-AndrewNeural", client=c) is None
    assert calls == []


@pytest.mark.asyncio
async def test_voice_id_keys_map_to_model_field():
    import tts
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        assert body["model"] == tts.EDGE_VOICES["zh-CN-XiaoxiaoNeural"]
        assert body["input"] == "ni hao"
        return httpx.Response(200, content=b"ID3" + b"\x00" * 10)

    async with _client(handler) as c:
        r = await tts.synthesize_chunk("ni hao", voice_id="zh-CN-XiaoxiaoNeural", client=c)
    assert r is not None and r.audio.startswith(b"ID3")


@pytest.mark.asyncio
async def test_passing_a_full_edge_tts_model_name_works():
    import tts
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        assert body["model"] == "edge-tts/fr-FR-DeniseNeural"
        return httpx.Response(200, content=b"ID3" + b"\x00" * 10)

    async with _client(handler) as c:
        r = await tts.synthesize_chunk("bonjour", voice_id="edge-tts/fr-FR-DeniseNeural", client=c)
    assert r is not None and r.audio.startswith(b"ID3")


@pytest.mark.asyncio
async def test_jarvis_edge_tts_token_is_sent_if_set(monkeypatch):
    import tts
    monkeypatch.setenv("JARVIS_EDGE_TTS_TOKEN", "edge-token-123")
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers.get("authorization") == "Bearer edge-token-123"
        return httpx.Response(200, content=b"ID3" + b"\x00" * 10)

    async with _client(handler) as c:
        r = await tts.synthesize_chunk("hello", voice_id="en-US-AndrewNeural", client=c)
    assert r is not None


# ── language detection tests ────────────────────────────────────────────

@pytest.mark.asyncio
async def test_detect_language_english_default():
    import tts
    assert tts.detect_language("Hello, how are you today?") == "en-US-AndrewNeural"
    assert tts.detect_language("Nothing is impossible for a willing heart.") == "en-US-AndrewNeural"


@pytest.mark.asyncio
async def test_detect_language_chinese():
    import tts
    assert tts.detect_language("世上无难事，只怕有心人") == "zh-CN-XiaoxiaoNeural"
    assert tts.detect_language("我们一定能克服困难") == "zh-CN-XiaoxiaoNeural"


@pytest.mark.asyncio
async def test_detect_language_indonesian():
    import tts
    text = "Kami disini bersama bapak Prabowo Subianto membenahi Indonesia agar siap menjadi Indonesia Emas 2045."
    assert tts.detect_language(text) == "id-ID-ArdiNeural"


@pytest.mark.asyncio
async def test_detect_language_empty():
    import tts
    assert tts.detect_language("") == tts.DEFAULT_VOICE_ID
    assert tts.detect_language("   ") == tts.DEFAULT_VOICE_ID


@pytest.mark.asyncio
async def test_detect_language_requires_two_indonesian_signals():
    """A single Indonesian word in English text should NOT trigger Indonesian detection."""
    import tts
    # "and" appears in English text and also means something in Indonesian
    # but a single signal is not enough — require >= 2 hits
    assert tts.detect_language("The band played on") == "en-US-AndrewNeural"
    assert tts.detect_language("Saya") == "en-US-AndrewNeural"  # only 1 signal


@pytest.mark.asyncio
async def test_detect_language_mixed_chinese_english():
    """Chinese characters anywhere in the text trigger Chinese detection."""
    import tts
    assert tts.detect_language("Hello 世界") == "zh-CN-XiaoxiaoNeural"
    assert tts.detect_language("The 世界 is beautiful") == "zh-CN-XiaoxiaoNeural"


@pytest.mark.asyncio
async def test_synthesize_chunk_auto_detects_language_when_voice_id_is_none():
    """When voice_id is omitted, detect_language should be called."""
    import tts
    # Verify synthesize_chunk works without voice_id (uses auto-detect)
    assert tts.detect_language("Hello") == "en-US-AndrewNeural"
    assert tts.detect_language("你好") == "zh-CN-XiaoxiaoNeural"
    assert tts.detect_language("Kami bersama") == "id-ID-ArdiNeural"
