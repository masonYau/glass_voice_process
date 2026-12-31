"""方案 B 全程使用合成信号和本地假响应，禁止测试访问云端。"""
import io
import json
import urllib.error
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

from glass_voice_process.cli import main
from glass_voice_process.plan_b import PlanBConfig, PlanBError, _cuts, transcribe_b
from glass_voice_process.plan_b.client import ARK, DASH, Client
from glass_voice_process.plan_b.recognize import _parse_ark, _parse_qwen
from glass_voice_process.transcribe import verify


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setenv("ARK_API_KEY", "test-ark")
    monkeypatch.setenv("DASHSCOPE_API_KEY", "test-dash")
    monkeypatch.delenv("GLASS_VOICE_ALLOW_REAL_UPLOAD", raising=False)
    monkeypatch.delenv("GLASS_VOICE_PRIVATE_MARKERS", raising=False)
    monkeypatch.setattr("urllib.request.build_opener", lambda *_: pytest.fail("意外网络请求"))


@pytest.fixture
def audio(tmp_path):
    y = np.sin(2 * np.pi * 220 * np.arange(40000) / 16000)
    wav = tmp_path / "sample.wav"
    sf.write(wav, 0.15 * y, 16000)
    sf.write(tmp_path / "sample_balanced.wav", 0.35 * y, 16000)
    (tmp_path / "sample_segments.csv").write_text("speaker,start_s,end_s\nwearer,0.1,1.7\npartner_1,2,2.4\n")
    return wav


def ark(text):
    row = dict(start=0.1, end=0.4, text=text, speaker="对话者1")
    return {"choices": [{"message": {"content": json.dumps({"utterances": [row]})}, "finish_reason": "stop"}]}


def qwen():
    return {"output": {"sentence": {"words": [
        {"begin_time": 25, "end_time": 200, "text": "唔"},
        {"begin_time": 200, "end_time": 320, "text": "知", "punctuation": "。"},
        {"begin_time": 340, "end_time": 420, "text": "啊"},
    ]}}}


def fake_service(monkeypatch):
    calls = []

    def send(self, url, payload):
        body = json.loads(payload)
        calls.append((url, body))
        if url == DASH:
            return qwen()
        content = body["messages"][0]["content"]
        return ark("复核结果。" if len(content) == 3 else "豆包候选。")

    monkeypatch.setattr(Client, "_send", send)
    return calls


def test_cli_end_to_end_and_replay(audio, monkeypatch, tmp_path):
    calls = fake_service(monkeypatch)
    out = tmp_path / "out"
    args = ["transcribe-b", str(audio), "--tracks-dir", str(tmp_path), "-o", str(out),
            "--ark-model", "custom-ark", "--asr-model", "custom-asr", "--workers", "2"]
    assert main([*args, "--allow-cloud"]) == 0
    assert len(calls) == 5
    assert [b["model"] for url, b in calls if url == DASH] == ["custom-asr"] * 2
    assert all(b["model"] == "custom-ark" for url, b in calls if url == ARK)
    assert all(b["parameters"]["keep_dialect"] for url, b in calls if url == DASH)
    first, second, prompt = calls[-1][1]["messages"][0]["content"]
    assert first["input_audio"]["data"] != second["input_audio"]["data"]
    assert {first["input_audio"]["data"], second["input_audio"]["data"]} == {
        b["input"]["messages"][0]["content"][0]["input_audio"]["data"].split(",")[1]
        for url, b in calls if url == DASH}
    for fragment in ("豆包原声", "豆包调音", "千问原声", "千问调音", "0.1-1.7 wearer", "唔知。", "豆包候选。"):
        assert fragment in prompt["text"]
    md = out / "sample_transcript.md"
    js = out / "sample_transcript.json"
    assert main(["verify", str(md), str(js)]) == 0
    res = json.loads(js.read_text(encoding="utf-8"))
    assert res["meta"]["framework"] == "F5"
    assert len(res["meta"]["chunks"][0]["candidates"]) == 4
    assert "复核结果。" in md.read_text(encoding="utf-8")
    assert "豆包候选" not in md.read_text(encoding="utf-8")
    assert "test-ark" not in js.read_text(encoding="utf-8")
    monkeypatch.delenv("ARK_API_KEY")
    monkeypatch.delenv("DASHSCOPE_API_KEY")
    assert main([*args, "--cache-only"]) == 0
    assert len(calls) == 5
    replay = json.loads(js.read_text(encoding="utf-8"))
    assert replay["meta"]["cache_hits"] == 5 and replay["meta"]["http_requests"] == 0
    assert replay["utterances"] == res["utterances"]
    assert not verify(md.read_text(encoding="utf-8").replace("复核", "改动"), replay["utterances"])["ok"]


def test_multichunk_and_candidate_timestamps(audio, tmp_path, monkeypatch):
    fake_service(monkeypatch)
    result = transcribe_b(audio, tracks_dir=tmp_path, cache_dir=tmp_path / "cache",
                          config=PlanBConfig(chunk=1), allow_cloud=True)
    assert [u.start for u in result.utterances] == [0.1, 1.1, 1.95]
    assert [u.asr["chunk"] for u in result.utterances] == [1, 2, 3]
    assert all(c["candidates"]["豆包原声"][0]["start"] == 0.1 for c in result.meta["chunks"])
    assert list(_cuts([], 71, 35)) == [(0, 35), (35, 70), (70, 71)]
    assert list(_cuts([(0, 24, "a"), (28, 40, "b")], 40, 35)) == [(0, 26), (26, 40)]


def test_auto_v3_reuses_saved_track_cache(audio, tmp_path, monkeypatch):
    from glass_voice_process.result import read_segments

    calls = fake_service(monkeypatch)
    cache = tmp_path / "cache"
    original = transcribe_b(audio, tracks_dir=tmp_path, cache_dir=cache, allow_cloud=True)
    assert len(calls) == 5

    def pipeline(method, model_dir, log):
        assert method == "v3"
        balanced, sr = sf.read(tmp_path / "sample_balanced.wav", dtype="float32")
        segments = read_segments(tmp_path / "sample_segments.csv")
        return lambda raw, sr: SimpleNamespace(balanced=balanced, segments=segments)

    monkeypatch.setattr("glass_voice_process.plan_b.Pipeline", pipeline)
    replay = transcribe_b(audio, cache_dir=cache, cache_only=True)
    assert replay.markdown == original.markdown
    assert replay.meta["cache_hits"] == 5 and len(calls) == 5
    with pytest.raises(PlanBError, match="离线缓存未命中"):
        transcribe_b(audio, cache_dir=cache, cache_only=True, config=PlanBConfig(ark_model="other"))


def test_privacy_and_missing_keys_before_processing(audio, tmp_path, monkeypatch):
    kwargs = dict(tracks_dir=tmp_path, cache_dir=tmp_path / "cache")
    assert main(["transcribe-b", str(audio)]) == 2
    with pytest.raises(PlanBError, match="allow-cloud"):
        transcribe_b(audio, **kwargs)
    monkeypatch.setenv("GLASS_VOICE_PRIVATE_MARKERS", "sample_balanced")
    with pytest.raises(PlanBError, match="实采"):
        transcribe_b(audio, allow_cloud=True, **kwargs)
    with pytest.raises(PlanBError, match="实采"):
        transcribe_b(tmp_path / "用户侧实采" / "x.wav", allow_cloud=True, **kwargs)
    monkeypatch.delenv("ARK_API_KEY")
    with pytest.raises(PlanBError, match="ARK_API_KEY"):
        transcribe_b(audio, allow_cloud=True, allow_real_upload=True, **kwargs)
    with pytest.raises(PlanBError, match="离线缓存未命中"):
        transcribe_b(audio, cache_only=True, **kwargs)
    assert not kwargs["cache_dir"].exists()


def test_invalid_track_and_failed_review(audio, tmp_path, monkeypatch):
    cache = tmp_path / "responses"
    kwargs = dict(tracks_dir=tmp_path, cache_dir=cache, allow_cloud=True)
    info = tmp_path / "sample_result.json"
    info.write_text('{"method":"v4"}')
    with pytest.raises(PlanBError, match="v3"):
        transcribe_b(audio, **kwargs)
    info.unlink()

    def bad_review(self, url, payload):
        if url == DASH:
            return qwen()
        return {"choices": []} if len(json.loads(payload)["messages"][0]["content"]) == 3 else ark("好")

    monkeypatch.setattr(Client, "_send", bad_review)
    with pytest.raises(PlanBError, match="复核失败"):
        transcribe_b(audio, **kwargs)
    assert len(list(cache.glob("*.json"))) == 4
    calls = fake_service(monkeypatch)
    result = transcribe_b(audio, **kwargs)
    assert len(calls) == 1 and result.meta["cache_hits"] == 4
    sf.write(tmp_path / "sample_balanced.wav", np.zeros(16000), 16000)
    with pytest.raises(PlanBError, match="等长"):
        transcribe_b(audio, **kwargs)


@pytest.mark.parametrize("kw", [{"chunk": 0}, {"chunk": float("nan")}, {"workers": 5}, {"retries": -1}, {"timeout": 0}])
def test_bad_config(kw):
    with pytest.raises(ValueError):
        PlanBConfig(**kw)


def test_parsing():
    assert [r["text"] for r in _parse_qwen(qwen())] == ["唔知。", "啊"]
    r = ark("好")
    r["choices"][0]["finish_reason"] = "length"
    with pytest.raises(PlanBError):
        _parse_ark(r)
    assert _parse_ark({"choices": [{"message": {"content": '{"utterances":[]}'}}]}) == []


def test_qwen_no_words_is_an_empty_cached_candidate(monkeypatch, tmp_path):
    class Opener:
        def open(self, req, timeout):
            data = b'{"code":"CLIENT_ERROR","message":"ASR_RESPONSE_HAVE_NO_WORDS"}'
            raise urllib.error.HTTPError(DASH, 400, "Bad Request", {}, io.BytesIO(data))

    monkeypatch.setattr("urllib.request.build_opener", lambda *_: Opener())
    client = Client(tmp_path, cache_only=False, timeout=1, retries=2)
    assert client.call(DASH, {}, _parse_qwen) == []
    assert client.requests == 1
    offline_client = Client(tmp_path, cache_only=True, timeout=1, retries=0)
    assert offline_client.call(DASH, {}, _parse_qwen) == []
    assert offline_client.hits == 1 and offline_client.requests == 0


@pytest.mark.parametrize("url, data", [
    (DASH, b"bad request"),
    (DASH, b'{"code":"CLIENT_ERROR","message":"other error"}'),
    (DASH, b'{"code":"OTHER","message":"ASR_RESPONSE_HAVE_NO_WORDS"}'),
    (ARK, b'{"code":"CLIENT_ERROR","message":"ASR_RESPONSE_HAVE_NO_WORDS"}'),
])
def test_other_bad_requests_still_fail(monkeypatch, tmp_path, url, data):
    class Opener:
        def open(self, req, timeout):
            raise urllib.error.HTTPError(url, 400, "Bad Request", {}, io.BytesIO(data))

    monkeypatch.setattr("urllib.request.build_opener", lambda *_: Opener())
    client = Client(tmp_path, cache_only=False, timeout=1, retries=2)
    with pytest.raises(PlanBError, match="^HTTP 400$"):
        client.call(url, {}, _parse_qwen if url == DASH else _parse_ark)
    assert client.requests == 1 and not list(tmp_path.iterdir())


@pytest.mark.parametrize("status, expected", [(401, 1), (429, 3), (503, 3)])
def test_retries_and_safe_error(monkeypatch, tmp_path, status, expected):
    class Opener:
        def open(self, req, timeout):
            assert req.get_header("Authorization") == "Bearer test-ark"
            raise urllib.error.HTTPError(ARK, status, "private detail", {}, None)

    monkeypatch.setattr("urllib.request.build_opener", lambda *_: Opener())
    monkeypatch.setattr("time.sleep", lambda _: None)
    client = Client(tmp_path, cache_only=False, timeout=1, retries=2)
    with pytest.raises(PlanBError, match=f"^HTTP {status}$"):
        client.call(ARK, {}, _parse_ark)
    assert client.requests == expected
