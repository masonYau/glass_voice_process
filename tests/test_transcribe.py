"""转写流程中不依赖模型的部分：分段、组稿、原话校验、大模型字段过滤。不使用任何录音。"""
import numpy as np
import pytest

from glass_voice_process.transcribe import compose, timeline
from glass_voice_process.transcribe.verify import verify
from glass_voice_process.transcribe.asr import join_units, units
from glass_voice_process.utils import Segment


def _utt(uid, sp, s, e, text, uncertain=(), unit_times=None, descriptors=()):
    u = timeline.Utterance(uid, sp, s, e, -30.0)
    us = units(text)
    u.asr = {"text": text, "raw": join_units(us), "units": us, "unit_times": unit_times or [],
             "uncertain": list(uncertain), "agreement": 1.0, "empty": not us}
    u.labels = {"emotion": {"label": "平静", "conf": None}, "events": [], "descriptors": list(descriptors)}
    return u


def test_units_and_join():
    assert units("你好，Hello world！今天20度。") == ["你", "好", "hello", "world", "今", "天", "20", "度"]
    assert join_units(["我", "用", "ok", "google", "啊"]) == "我用ok google啊"


def test_build_merges_and_marks_overlap():
    segs = [Segment(0.0, 1.0, "wearer", -20), Segment(1.2, 2.0, "wearer", -22),
            Segment(1.7, 3.0, "partner_1", -45, overlap=0.1), Segment(5.0, 6.0, "partner_1", -45)]
    tr = {"wearer": np.zeros(16000 * 7, np.float32), "partner_1": np.zeros(16000 * 7, np.float32)}
    us = timeline.build(segs, tr)
    assert [(u.speaker, u.start, u.end) for u in us] == [("wearer", 0.0, 2.0), ("partner_1", 1.7, 3.0),
                                                         ("partner_1", 5.0, 6.0)]
    assert us[0].overlap and us[1].overlap and not us[2].overlap


def test_render_then_verify_passes_with_uncertain_and_pause():
    a = _utt("u001", "wearer", 0, 3, "我们明天去吃火锅吧？",
             uncertain=[{"unit_start": 6, "unit_end": 8, "paraformer": "火锅", "sensevoice": "火过"}],
             unit_times=[0.1 * i for i in range(9)],
             descriptors=[{"text": "迟疑，停顿 1.0 s", "t": 0.25, "conf": 0.5, "kind": "pause"}])
    b = _utt("u002", "partner_1", 3.2, 4, "好啊。")
    for u in (a, b):
        u.directions = compose.rules_directions(u, {})
    md = compose.render("demo", [a, b], {}, [], {"composer": "rules"})
    assert "⟦火锅⟧[^1]" in md and "」（迟疑，停顿 1.0 s）「" in md
    c = verify(md, [a, b])
    assert c["ok"], c["errors"]
    assert c["uncertain_marks"] == 1 and c["checked_words"] == 11


def test_verify_catches_changed_word_and_missing_line():
    a = _utt("u001", "wearer", 0, 2, "今天天气不错。")
    b = _utt("u002", "partner_1", 2, 3, "是的。")
    for u in (a, b):
        u.directions = {"manner": "", "after": ""}
    md = compose.render("demo", [a, b], {}, [], {"composer": "rules"})
    bad = md.replace("不错", "很好")
    errs = verify(bad, [a, b])["errors"]
    assert any(e["error"] == "原话与识别结果不一致" for e in errs)
    dropped = "\n".join(l for l in md.splitlines() if "u002" not in l)
    assert any(e["error"] == "该句未出现在稿中" for e in verify(dropped, [a, b])["errors"])


def test_verify_catches_words_leaking_into_directions():
    a = _utt("u001", "wearer", 0, 2, "我真的不想再说这件事了。")
    a.directions = {"manner": "不想再说这件事", "after": ""}
    md = compose.render("demo", [a], {}, [], {"composer": "x"})
    assert any("舞台说明" in e["error"] for e in verify(md, [a])["errors"])


def test_llm_fields_are_filtered():
    a = _utt("u001", "wearer", 0, 2, "我真的不想再说这件事了。")
    assert compose.validate("略显不耐烦", [a]) == "略显不耐烦"
    assert compose.validate("不想再说", [a]) is None             # 含原话片段
    assert compose.validate("「好」", [a]) is None                # 带引号
    assert compose.validate("非" * 30, [a]) is None               # 太长


class _FakeLLM:
    name = "fake"

    def __call__(self, prompt, audio=None):
        return '{"u001": {"manner": "略显不耐烦", "after": "叹气"}, "u002": {"manner": "复述：这件事", "after": ""}}'


def test_compose_with_llm_falls_back_per_utterance():
    a = _utt("u001", "wearer", 0, 2, "我真的不想再说这件事了。")
    b = _utt("u002", "partner_1", 2, 3, "那好吧。")
    info = compose.compose([a, b], {}, [], _FakeLLM())
    assert a.directions["manner"] == "略显不耐烦" and a.directions["after"] == "叹气"
    assert b.directions["manner"] == compose.rules_directions(b, {})["manner"]      # 不合格字段退回规则
    assert info["rejected"][0]["id"] == "u002" and info["rejected"][0]["fields"] == ["manner"]
    md = compose.render("demo", [a, b], {}, [], info)
    assert verify(md, [a, b])["ok"]


def test_openai_composer_refuses_remote_host():
    with pytest.raises(ValueError):
        compose.OpenAIChat(base_url="https://api.example.com/v1")


class _FlakyLLM:
    """第一次只回答第一句、第二次返回非 JSON，之后正常。"""
    name = "flaky"

    def __init__(self):
        self.n = 0

    def __call__(self, prompt, audio=None):
        import json as _j
        import re as _re
        self.n += 1
        ids = _re.findall(r'"id": "(u\d+)"', prompt)
        if self.n == 1:
            return _j.dumps({ids[0]: {"manner": "平静", "after": ""}})
        if self.n == 2:
            return "抱歉"
        return _j.dumps({i: {"manner": "犹豫", "after": ""} for i in ids})


def test_compose_retries_missing_and_failed_batches():
    us = [_utt(f"u{i:03d}", "wearer", i, i + 1, t) for i, t in enumerate(["你好。", "今天下雨。", "我们走吧。", "好的。"], 1)]
    info = compose.compose(us, {}, [], _FlakyLLM(), chunk=4)
    assert [u.directions["source"] for u in us] == ["flaky"] * 4
    assert info["rejected"] == [] and info["calls"] >= 3


def test_cloud_omni_requires_explicit_opt_in(monkeypatch):
    with pytest.raises(ValueError):
        compose.CloudOmniChat()                           # 没有 allow_remote
    monkeypatch.delenv("DASHSCOPE_API_KEY", raising=False)
    with pytest.raises(ValueError):
        compose.CloudOmniChat(allow_remote=True)          # 没有 API Key


def test_cli_refuses_real_recordings_for_cloud(tmp_path, monkeypatch):
    monkeypatch.delenv("GLASS_VOICE_ALLOW_REAL_UPLOAD", raising=False)
    from glass_voice_process.cli import main
    p = tmp_path / "用户侧实采" / "a.wav"
    assert main(["transcribe", str(p), "--composer", "cloud-omni"]) == 2                    # 未加 --allow-cloud
    assert main(["transcribe", str(p), "--composer", "cloud-omni", "--allow-cloud"]) == 2   # 实采路径


def test_private_markers_from_env(monkeypatch, tmp_path):
    from glass_voice_process.privacy import is_private
    f = tmp_path / "outputs_secret" / "a_balanced.wav"
    assert not is_private(f)
    monkeypatch.setenv("GLASS_VOICE_PRIVATE_MARKERS", "outputs_secret;other")
    assert is_private(f) and is_private(tmp_path / "用户侧实采" / "x.wav")


def test_context_leak_detection():
    from glass_voice_process.transcribe import is_context_leak
    assert is_context_leak("这是用智能眼镜录下的日常对话中的一段，说话人是对话者1。")
    assert is_context_leak("这导致是不是这个。", ["佩戴者：这导致，是不是这个？"])
    assert not is_context_leak("嗯。", ["佩戴者：嗯。"])
    assert not is_context_leak("加个风扇就好了。", ["佩戴者：这里通风不好。"])
