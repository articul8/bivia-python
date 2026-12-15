"""Unit tests for the Bivia Python SDK (v1.1.0 API parity).

Uses httpx.MockTransport -- no live API key or network access required.
"""

from __future__ import annotations

import asyncio
import json
from datetime import datetime, timedelta, timezone
from email.utils import format_datetime
from pathlib import Path
from typing import Any, Callable, List

import httpx
import pytest

import bivia
from bivia import (
    AsyncBivia,
    AudioAttributeDecision,
    BatchBooleanAnswer,
    BatchBoxAnswer,
    BatchChoiceAnswer,
    BatchResponse,
    BatchScoreAnswer,
    BatchSetAnswer,
    BatchUsage,
    Bivia,
    BooleanDecision,
    Capabilities,
    CategoricalDecision,
    ChoiceDecision,
    DecideDecision,
    EvidenceSpan,
    ExtractDecision,
    ExtractValue,
    GroundDecision,
    Health,
    InsightsDecision,
    LocalizationDecision,
    ModelInfo,
    PayloadTooLargeError,
    QuestionBatchResponse,
    Readiness,
    ScoreDecision,
    SetDecision,
    SignalRef,
    SpanDecision,
    VideoGroundDecision,
)
from bivia._errors import RateLimitError, UnprocessableEntityError
from bivia._files import extract_files, has_files
from bivia._http import _MAX_RETRY_AFTER_SECONDS, _parse_retry_after
from bivia.types import parse_decision


def _make_client(
    handler: Callable[[httpx.Request], httpx.Response],
    *,
    max_retries: int = 2,
) -> Bivia:
    client = Bivia(api_key="test-key", base_url="https://api.test/bivia", max_retries=max_retries)
    client._http._client = httpx.Client(
        transport=httpx.MockTransport(handler),
        headers=client._http._client.headers,
    )
    return client


def _make_async_client(
    handler: Callable[[httpx.Request], httpx.Response],
    *,
    max_retries: int = 2,
) -> AsyncBivia:
    client = AsyncBivia(api_key="test-key", base_url="https://api.test/bivia", max_retries=max_retries)
    client._http._client = httpx.AsyncClient(
        transport=httpx.MockTransport(handler),
        headers=client._http._client.headers,
    )
    return client


def _base_envelope(decision_type: str, **extra: Any) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "type": decision_type,
        "status": "answered",
        "abstain": False,
        "abstain_reason": None,
        "mode": "fast",
        "policy": "fast-1",
        "thought": False,
        "verification": {"performed": False, "result": ""},
        "evidence": {"spans": []},
        "latency_ms": 12.5,
        "model": "dec-1",
        "input_tokens": 42,
        "billable_tokens": 1000,
    }
    payload.update(extra)
    return payload


# ── Version ──────────────────────────────────────────────────

def test_version_is_1_1_0():
    assert bivia.__version__ == "1.1.0"


# ── Audio Resource ───────────────────────────────────────────

def test_audio_attribute_json_and_multipart(tmp_path: Path):
    seen_requests: List[httpx.Request] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen_requests.append(req)
        return httpx.Response(200, json={
            "type": "attribute",
            "attribute": "emotion",
            "value": "angry",
            "label": "angry",
            "scores": {"angry": 0.88, "neutral": 0.12},
            "status": "answered",
            "abstain": False,
            "input_tokens": 100,
            "image_tokens": 0,
            "billable_tokens": 1000,
        })

    client = _make_client(handler)
    res = client.audio.attribute(attr="emotion", audio=[{"url": "https://example.com/clip.wav"}])
    assert isinstance(res, AudioAttributeDecision)
    assert res.attribute == "emotion"
    assert res.value == "angry"
    assert res.scores["angry"] == 0.88
    assert seen_requests[0].url.path == "/bivia/audio/attribute"
    assert json.loads(seen_requests[0].content)["attr"] == "emotion"

    # Multipart audio file upload
    wav = tmp_path / "sample.wav"
    wav.write_bytes(b"RIFF....WAVE")
    res2 = client.audio.attribute(attr="sound_event", audio=[wav])
    assert isinstance(res2, AudioAttributeDecision)
    assert "multipart/form-data" in seen_requests[1].headers["content-type"]
    assert b'name="audio"' in seen_requests[1].content


# ── Service Resource ─────────────────────────────────────────

def test_service_health_and_ready():
    def handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/bivia/health":
            return httpx.Response(200, json={
                "status": "ok",
                "ready": True,
                "model": "dec-1",
                "capabilities": {"decision_types": ["boolean", "choice"]},
                "gpu_memory_mb": 4096,
            })
        if req.url.path == "/bivia/ready":
            return httpx.Response(200, json={"ready": True, "queue_depth": 0})
        raise AssertionError(f"Unexpected path {req.url.path}")

    client = _make_client(handler)
    health = client.service.health()
    assert isinstance(health, Health)
    assert health.status == "ok"
    assert health.ready is True
    assert health.model == "dec-1"

    readiness = client.service.ready()
    assert isinstance(readiness, Readiness)
    assert readiness.ready is True


# ── Grounding Resource ───────────────────────────────────────

def test_grounding_image_params_and_schema():
    captured: dict[str, Any] = {}

    def handler(req: httpx.Request) -> httpx.Response:
        captured["path"] = req.url.path
        captured["body"] = json.loads(req.content)
        return httpx.Response(200, json={
            "type": "ground",
            "value": [{"label": "dent", "box": [10, 20, 300, 400], "score": 0.91}],
            "count": 1,
            "found": True,
            "grounded": True,
            "input_tokens": 500,
            "image_tokens": 450,
            "billable_tokens": 1000,
        })

    client = _make_client(handler)
    res = client.grounding.image(
        question="dent",
        images=[{"url": "https://example.com/car.jpg"}],
        mode="deep",
        min_region_patches=4,
        allow_abstain=True,
    )
    assert captured["path"] == "/bivia/ground"
    assert captured["body"]["mode"] == "deep"
    assert captured["body"]["min_region_patches"] == 4
    assert captured["body"]["allow_abstain"] is True
    assert "state" not in captured["body"]
    assert "documents" not in captured["body"]
    assert isinstance(res, GroundDecision)
    assert res.count == 1
    assert res.found is True
    assert res.context_tokens is None
    assert res.processed_tokens is None


def test_grounding_video_unified_post_ground():
    captured: List[dict[str, Any]] = []

    def handler(req: httpx.Request) -> httpx.Response:
        captured.append({"path": req.url.path, "body": json.loads(req.content)})
        return httpx.Response(200, json={
            "type": "video_ground",
            "kind": "object",
            "duration_s": 12.0,
            "scanned": 24,
            "truncated": False,
            "hits": [{"start": 2.0, "end": 4.5, "peak_t": 3.0, "confidence": 0.9, "boxes": None}],
            "audio": {"transcript": "alarm triggered"},
            "input_tokens": 1200,
            "image_tokens": 1100,
            "billable_tokens": 1200,
        })

    client = _make_client(handler)
    res = client.grounding.video(video={"url": "https://example.com/a.mp4"}, question="red lamp")
    assert isinstance(res, VideoGroundDecision)
    assert res.hits[0].boxes == []
    assert res.audio == {"transcript": "alarm triggered"}
    assert captured[0]["path"] == "/bivia/ground"
    assert captured[0]["body"]["question"] == "red lamp"

    # Deprecated query alias still works
    res2 = client.grounding.video(video={"url": "https://example.com/a.mp4"}, query="red lamp")
    assert isinstance(res2, VideoGroundDecision)
    assert captured[1]["path"] == "/bivia/ground"
    assert captured[1]["body"]["question"] == "red lamp"
    assert "query" not in captured[1]["body"]

    with pytest.raises(ValueError):
        client.grounding.video(video={"url": "https://example.com/a.mp4"})


# ── Data Science (/ds) Resource & Multipart Signals ──────────

def test_data_decide_insights_when_set_and_multipart_signal(tmp_path: Path):
    responses = [
        # insights
        {
            "type": "insights",
            "value": ["Strong upward trend"],
            "insights": [
                {
                    "category": "trend",
                    "finding": "Strong upward trend",
                    "confidence": 0.99,
                    "evidence": "Mann-Kendall tau=+1.00",
                    "signal": "temp",
                }
            ],
            "summary": "Upward trend detected.",
            "status": "answered",
            "abstain": False,
        },
        # localization (when)
        {
            "type": "localization",
            "value": [
                {
                    "signal": "pressure",
                    "kind": "spike",
                    "at": {"index": 42, "seconds": 4.2},
                    "span": {
                        "start": {"index": 40, "seconds": 4.0},
                        "end": {"index": 45, "seconds": 4.5},
                    },
                    "detail": "Spike above 3 sigma",
                    "confidence": 0.95,
                }
            ],
            "summary": "Spike at 4.2s.",
            "status": "answered",
        },
        # set
        _base_envelope("set", value=["drift"], probabilities={"drift": 0.91, "spike": 0.12}),
    ]
    seen: List[httpx.Request] = []

    def handler(req: httpx.Request) -> httpx.Response:
        idx = len(seen)
        seen.append(req)
        return httpx.Response(200, json=responses[idx])

    client = _make_client(handler)

    # 1. Insights with SignalRef (1-D) + audio
    r_ins = client.data.decide(
        question="What stands out?",
        kind="insights",
        signals=[SignalRef(name="temp", data=[1.0, 2.0, 3.0], fs=10.0)],
        audio=[{"url": "https://example.com/note.wav"}],
    )
    assert isinstance(r_ins, InsightsDecision)
    assert r_ins.insights[0].signal == "temp"
    body0 = json.loads(seen[0].content)
    assert body0["audio"] == [{"url": "https://example.com/note.wav"}]
    assert body0["signals"] == [{"name": "temp", "data": [1.0, 2.0, 3.0], "fs": 10.0}]

    # 2. When (localization) with SignalRef (2-D + b64 + optional data)
    r_loc = client.data.decide(
        question="When did pressure spike?",
        kind="when",
        signals=[
            SignalRef(name="pressure", data=[[1.0, 2.0], [3.0, 4.0]]),
            SignalRef(name="raw", data="AAAA", channels=1, dtype="float32"),
            SignalRef(name="meta_only"),
        ],
    )
    assert isinstance(r_loc, LocalizationDecision)
    assert r_loc.value[0].at.index == 42
    assert r_loc.value[0].at.seconds == 4.2
    assert r_loc.value[0].span is not None
    assert r_loc.value[0].span.end.index == 45

    # 3. Multipart CSV signal upload
    csv_file = tmp_path / "sensor.csv"
    csv_file.write_text("t,v\n0,1.0\n1,9.5\n", encoding="utf-8")
    assert has_files({"signals": [csv_file]}) is True
    json_body, files = extract_files({"question": "Any drift?", "signals": [csv_file]})
    assert "signals" not in json_body
    assert files[0][0] == "signal"
    assert files[0][1][0] == "sensor.csv"

    r_set = client.data.decide(question="Which anomalies?", kind="set", signals=[csv_file])
    assert isinstance(r_set, SetDecision)
    assert r_set.probabilities == {"drift": 0.91, "spike": 0.12}
    assert "multipart/form-data" in seen[2].headers["content-type"]
    assert b'name="signal"' in seen[2].content


# ── Decisions: Question-Array Batching, Union /decide, Span Audio ──

def test_question_array_batching_on_all_six_decision_endpoints():
    captured_paths: List[str] = []

    def handler(req: httpx.Request) -> httpx.Response:
        captured_paths.append(req.url.path)
        body = json.loads(req.content)
        assert isinstance(body["question"], list)
        return httpx.Response(200, json={
            "model": "dec-1",
            "count": 2,
            "results": [
                _base_envelope("boolean", value="yes", probability=0.95),
                _base_envelope("score", value=0.8, levels={"0.8": 0.7}),
            ],
            "usage": {"input_tokens": 100, "billable_tokens": 1000},
        })

    client = _make_client(handler)
    r1 = client.decisions.boolean(question=["Q1", "Q2"], state="ctx")
    r2 = client.decisions.choice(question=["Q1", "Q2"], choices=["a", "b"])
    r3 = client.decisions.create(question=["Q1", "Q2"])
    r4 = client.decisions.score(question=["Q1", "Q2"], buckets=5)
    r5 = client.decisions.multi_select(question=["Q1", "Q2"], options=["x", "y"])
    r6 = client.decisions.span(question=["Q1", "Q2"], state="hello world", audio=[{"url": "https://a/b.wav"}])

    for res in (r1, r2, r3, r4, r5, r6):
        assert isinstance(res, QuestionBatchResponse)
        assert res.count == 2
        assert isinstance(res.results[0], BooleanDecision)
        assert isinstance(res.results[0], CategoricalDecision)
        assert isinstance(res.results[1], ScoreDecision)
    assert captured_paths == [
        "/bivia/boolean",
        "/bivia/choice",
        "/bivia/decide",
        "/bivia/score",
        "/bivia/set",
        "/bivia/span",
    ]


def test_decisions_create_union_and_optional_question():
    payloads = [
        _base_envelope("boolean", value="yes", probability=0.9, command="is it urgent", read_as={"read_as": "boolean"}),
        _base_envelope("choice", value="billing", probability=0.8),
        _base_envelope("score", value=7.5, levels={"7": 0.5, "8": 0.5}),
        _base_envelope("set", value=["a", "b"], probabilities={"a": 0.9, "b": 0.8}),
        _base_envelope("span", value=[{"start": 0, "end": 5, "text": "hello", "document": "doc.pdf"}]),
        {
            "type": "ground",
            "value": [{"label": "pump", "box": [0, 0, 100, 100]}],
            "count": 1,
            "found": True,
            "grounded": True,
            "read_as": {"read_as": "ground"},
        },
    ]
    seen_bodies: List[dict[str, Any]] = []

    def handler(req: httpx.Request) -> httpx.Response:
        idx = len(seen_bodies)
        seen_bodies.append(json.loads(req.content))
        return httpx.Response(200, json=payloads[idx])

    client = _make_client(handler)

    # Optional question for spoken-command audio
    r_bool = client.decisions.create(audio=[{"url": "https://example.com/cmd.wav"}])
    assert "question" not in seen_bodies[0]
    assert isinstance(r_bool, BooleanDecision)
    assert r_bool.command == "is it urgent"
    assert r_bool.read_as == {"read_as": "boolean"}
    assert r_bool.policy == "fast-1"

    assert isinstance(client.decisions.create(question="team?"), ChoiceDecision)
    assert isinstance(client.decisions.create(question="risk?"), ScoreDecision)
    assert isinstance(client.decisions.create(question="tags?"), SetDecision)
    r_span = client.decisions.create(question="where?")
    assert isinstance(r_span, SpanDecision)
    assert r_span.value[0].document == "doc.pdf"
    r_ground = client.decisions.create(question="box the pump")
    assert isinstance(r_ground, GroundDecision)
    assert r_ground.read_as == {"read_as": "ground"}


# ── Extract, Batch, Models Schemas ───────────────────────────

def test_extract_batch_and_models_schemas(tmp_path: Path):
    ev = ExtractValue.model_validate({
        "type": "extract",
        "field": "notice",
        "value": "60 days",
        "found": True,
        "grounded": True,
        "anchored": True,
        "document": "contract.pdf",
    })
    assert ev.field == "notice"
    assert ev.anchored is True
    assert ev.document == "contract.pdf"

    ed = ExtractDecision.model_validate({
        "type": "extract",
        "values": {"notice": ev.model_dump()},
        "grounded": True,
    })
    assert ed.values is not None
    assert ed.values["notice"].value == "60 days"

    # Batch schemas (optional model_version, abstain/abstain_reason, nullable selected)
    assert BatchSetAnswer.model_validate({"type": "set", "selected": None, "abstain": True, "abstain_reason": "low_conf"}).selected is None
    assert BatchChoiceAnswer.model_validate({"type": "choice", "abstain": False}).abstain is False
    assert BatchBooleanAnswer.model_validate({"type": "boolean", "abstain": False}).abstain is False
    assert BatchScoreAnswer.model_validate({"type": "score", "score": 0.75, "abstain": False}).score == 0.75
    assert BatchBoxAnswer.model_validate({"type": "box", "abstain": False}).abstain is False
    usage = BatchUsage.model_validate({"questions": 2, "input_tokens": 100, "billable_tokens": 1000})
    assert usage.context_tokens is None
    assert usage.processed_tokens is None

    # BatchResource: supports assets and rejects multipart file uploads
    captured: dict[str, Any] = {}

    def handler(req: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(req.content)
        return httpx.Response(200, json={
            "model": "dec-1",
            "answers": {"q1": {"type": "boolean", "probability": 0.9, "abstain": False}},
            "usage": {"questions": 1, "input_tokens": 50, "billable_tokens": 1000},
        })

    client = _make_client(handler)
    br = client.batch.create(
        questions={"q1": {"type": "boolean", "instructions": "Urgent?"}},
        assets={"img1": {"type": "image", "format": "jpeg", "data_base64": "AAAA"}},
    )
    assert isinstance(br, BatchResponse)
    assert br.model_version is None
    assert "img1" in captured["body"]["assets"]

    img_file = tmp_path / "photo.jpg"
    img_file.write_bytes(b"\xff\xd8\xff")
    with pytest.raises(ValueError, match="Multipart file uploads are not supported"):
        client.batch.create(
            questions={"q1": {"type": "boolean", "instructions": "Urgent?"}},
            images=[img_file],  # type: ignore[list-item]
        )

    # ModelInfo & Capabilities optional fields
    mi = ModelInfo.model_validate({"name": "dec-1"})
    assert mi.version is None
    assert mi.aliases is None
    mi2 = ModelInfo.model_validate({"name": "dec-1", "version": "1.1.0", "aliases": ["latest"]})
    assert mi2.aliases == ["latest"]

    cap = Capabilities.model_validate({"model": "dec-1", "extraction": {"enabled": True}, "openapi": "/openapi.json"})
    assert cap.extraction == {"enabled": True}
    assert cap.openapi == "/openapi.json"


# ── HTTP 413 & Retry-After Handling ──────────────────────────

def test_413_maps_to_payload_too_large_error():
    def handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(413, json={"detail": "Request body exceeds limit"})

    client = _make_client(handler, max_retries=0)
    with pytest.raises(PayloadTooLargeError) as exc_info:
        client.decisions.boolean(question="Big?", state="x")
    assert exc_info.value.status_code == 413


def test_retry_after_honored_on_429_and_503(monkeypatch: pytest.MonkeyPatch):
    sleeps: List[float] = []
    monkeypatch.setattr("bivia._http.time.sleep", lambda s: sleeps.append(s))

    attempts = 0

    def handler(req: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(429, headers={"Retry-After": "1.5"}, json={"detail": "rate limited"})
        if attempts == 2:
            future = format_datetime(datetime.now(timezone.utc) + timedelta(seconds=3), usegmt=True)
            return httpx.Response(503, headers={"Retry-After": future}, json={"detail": "cold start"})
        return httpx.Response(200, json={"ready": True})

    client = _make_client(handler, max_retries=2)
    res = client.service.ready()
    assert res.ready is True
    assert len(sleeps) == 2
    assert sleeps[0] == pytest.approx(1.5)
    assert 0.0 <= sleeps[1] <= 5.0

    # Direct parser edge cases
    assert _parse_retry_after("0") == 0.0
    assert _parse_retry_after("not-a-date") is None
    assert _parse_retry_after(None) is None


# ── Async Client Coverage ────────────────────────────────────

def test_async_client_new_resources_and_retry_after(monkeypatch: pytest.MonkeyPatch):
    sleeps: List[float] = []

    async def fake_sleep(s: float) -> None:
        sleeps.append(s)

    monkeypatch.setattr("asyncio.sleep", fake_sleep)

    calls = 0

    def handler(req: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if req.url.path == "/bivia/audio/attribute":
            if calls == 1:
                return httpx.Response(503, headers={"Retry-After": "0.25"}, json={"detail": "warming"})
            return httpx.Response(200, json={
                "type": "attribute",
                "attribute": "emotion",
                "value": "calm",
                "label": "calm",
                "scores": {"calm": 0.95},
                "status": "answered",
            })
        if req.url.path == "/bivia/ready":
            return httpx.Response(200, json={"ready": True})
        if req.url.path == "/bivia/ground":
            body = json.loads(req.content)
            assert body["question"] == "red lamp"
            return httpx.Response(200, json={
                "type": "video_ground",
                "kind": "object",
                "duration_s": 5.0,
                "hits": [],
            })
        raise AssertionError(f"Unexpected path {req.url.path}")

    async def run() -> None:
        async with _make_async_client(handler, max_retries=2) as client:
            attr = await client.audio.attribute(attr="emotion", audio=[{"url": "https://a/b.wav"}])
            assert isinstance(attr, AudioAttributeDecision)
            assert attr.value == "calm"
            ready = await client.service.ready()
            assert ready.ready is True
            vg = await client.grounding.video(video={"url": "https://a/v.mp4"}, query="red lamp")
            assert isinstance(vg, VideoGroundDecision)

    asyncio.run(run())
    assert sleeps == [pytest.approx(0.25)]


# ── PR #5 Review Fixes ───────────────────────────────────────

def test_abstained_null_value_coerced_to_empty_list():
    set_res = SetDecision.model_validate(_base_envelope("set", value=None, status="abstained", abstain=True))
    assert set_res.value == []

    span_res = SpanDecision.model_validate(_base_envelope("span", value=None, status="abstained", abstain=True))
    assert span_res.value == []

    ground_res = GroundDecision.model_validate({
        "type": "ground",
        "value": None,
        "status": "abstained",
        "abstain_reason": "low_confidence",
    })
    assert ground_res.value == []


def test_parse_decision_maps_decide_type_to_decide_decision():
    payload = _base_envelope("decide", value=None, status="abstained", abstain=True, abstain_reason="ambiguous")
    res = parse_decision(payload)
    assert isinstance(res, DecideDecision)
    assert isinstance(res, CategoricalDecision)
    assert res.type == "decide"

    client = _make_client(lambda req: httpx.Response(200, json=payload))
    res2 = client.decisions.create(question="unclear?")
    assert isinstance(res2, DecideDecision)


def test_retry_after_rejects_non_finite_and_caps_max_delay():
    assert _parse_retry_after("inf") is None
    assert _parse_retry_after("-inf") is None
    assert _parse_retry_after("nan") is None
    assert _parse_retry_after("NaN") is None
    assert _parse_retry_after("-5") == 0.0
    assert _parse_retry_after("9999") == _MAX_RETRY_AFTER_SECONDS
    far_future = format_datetime(datetime.now(timezone.utc) + timedelta(hours=2), usegmt=True)
    assert _parse_retry_after(far_future) == _MAX_RETRY_AFTER_SECONDS


def test_bare_string_and_bytes_rejected_for_audio_and_signals():
    client = _make_client(lambda req: httpx.Response(200, json={}))

    with pytest.raises(TypeError, match="bare str or bytes"):
        client.audio.attribute(attr="emotion", audio="clip.wav")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="bare str or bytes"):
        client.audio.attribute(attr="emotion", audio=b"RIFF")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="bare str or bytes"):
        client.data.decide(question="drift?", signals="sensor.csv")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="bare str or bytes"):
        client.data.decide(question="drift?", signals=b"t,v\n0,1\n")  # type: ignore[arg-type]

    async def run_async() -> None:
        async with _make_async_client(lambda req: httpx.Response(200, json={})) as aclient:
            with pytest.raises(TypeError, match="bare str or bytes"):
                await aclient.audio.attribute(attr="emotion", audio="clip.wav")  # type: ignore[arg-type]
            with pytest.raises(TypeError, match="bare str or bytes"):
                await aclient.data.decide(question="drift?", signals="sensor.csv")

    asyncio.run(run_async())


def test_batch_create_normalizes_signal_refs_sync_and_async():
    captured_bodies: List[dict[str, Any]] = []

    def handler(req: httpx.Request) -> httpx.Response:
        captured_bodies.append(json.loads(req.content))
        return httpx.Response(200, json={
            "model": "dec-1",
            "answers": {"q1": {"type": "boolean", "probability": 0.8, "abstain": False}},
            "usage": {"questions": 1, "input_tokens": 50, "billable_tokens": 1000},
        })

    sig = SignalRef(name="temp", data=[1.0, 2.0, 3.0], fs=10.0)
    client = _make_client(handler)
    client.batch.create(
        questions={"q1": {"type": "boolean", "instructions": "Overheating?"}},
        signals=[sig],
    )
    assert captured_bodies[0]["signals"] == [{"name": "temp", "data": [1.0, 2.0, 3.0], "fs": 10.0}]

    async def run_async() -> None:
        async with _make_async_client(handler) as aclient:
            await aclient.batch.create(
                questions={"q1": {"type": "boolean", "instructions": "Overheating?"}},
                signals=[sig],
            )

    asyncio.run(run_async())
    assert captured_bodies[1]["signals"] == [{"name": "temp", "data": [1.0, 2.0, 3.0], "fs": 10.0}]


def test_grounding_video_forwards_domain():
    captured: dict[str, Any] = {}

    def handler(req: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(req.content)
        return httpx.Response(200, json={
            "type": "video_ground",
            "kind": "object",
            "duration_s": 5.0,
            "hits": [],
        })

    client = _make_client(handler)
    client.grounding.video(
        video={"url": "https://example.com/a.mp4"},
        question="hard hat",
        domain="safety",
    )
    assert captured["body"]["domain"] == "safety"


def test_error_body_formatting():
    responses = [
        httpx.Response(413, json={"error": "Payload too large", "limit_mb": 10}),
        httpx.Response(422, json={"detail": [{"loc": ["body", "question"], "msg": "Field required", "type": "missing"}]}),
        httpx.Response(429, json={"message": "Rate limit exceeded"}),
        httpx.Response(400, json={"error": {"message": "Invalid input"}}),
        httpx.Response(400, json={"error": None}),
        httpx.Response(500, text=""),
    ]
    idx = 0

    def handler(req: httpx.Request) -> httpx.Response:
        nonlocal idx
        resp = responses[idx]
        idx += 1
        return resp

    client = _make_client(handler, max_retries=0)

    with pytest.raises(PayloadTooLargeError) as e413:
        client.decisions.boolean(question="Big?")
    assert e413.value.message == "Payload too large (limit: 10 MB)"

    with pytest.raises(UnprocessableEntityError) as e422:
        client.decisions.boolean(question="Bad?")
    assert e422.value.message == "body.question: Field required"

    with pytest.raises(RateLimitError) as e429:
        client.decisions.boolean(question="Fast?")
    assert e429.value.message == "Rate limit exceeded"

    with pytest.raises(bivia.BadRequestError) as e400:
        client.decisions.boolean(question="Oops?")
    assert e400.value.message == "Invalid input"

    with pytest.raises(bivia.BadRequestError) as e400_null:
        client.decisions.boolean(question="Null error?")
    assert e400_null.value.message != "None"

    with pytest.raises(bivia.InternalServerError) as e500:
        client.decisions.boolean(question="Boom?")
    assert e500.value.message == "HTTP 500"
