"""把云端整段识别出的文字对齐回录音时间，并按 v3/v4 分段定说话人、分句。

强制对齐用 FunASR 的时间戳预测模型 fa-zh（iic/speech_timestamp_prediction-v1-16k-offline），本机运行：
给定音频和文字（逐字空格分隔），输出每个字的起止时间。模型放在模型目录的 fa-zh/ 下。
fa-zh 的词表是中文字；英文词、数字等不在词表里的单位不送对齐，时间按前后字插值。
"""
from __future__ import annotations

import re

import numpy as np

from ..audio import SR
from .asr import PUNCT, _UNIT

_HAN = re.compile(r"[一-鿿]")
SENT_END = set("。！？!?…")


def tokenize(text: str) -> list[dict]:
    """切成单位并记下每个单位后面跟的标点：[{"u": 单位, "p": 后续标点}]（英文词、数字串各算一个单位）。"""
    out = []
    for t in _UNIT.findall(text or ""):
        if t in PUNCT:
            if out:
                out[-1]["p"] += t
        else:
            out.append({"u": t, "p": ""})
    return out


class ForcedAligner:
    def __init__(self, model_dir=None):
        from ..models import model_dir as _md
        d = _md(model_dir) / "fa-zh"
        if not (d / "model.pt").exists():
            raise FileNotFoundError(f"缺少对齐模型 {d}（ModelScope iic/speech_timestamp_prediction-v1-16k-offline）")
        from funasr import AutoModel
        self.m = AutoModel(model=str(d), disable_update=True, log_level="ERROR")

    def __call__(self, y: np.ndarray, toks: list[dict], t0: float = 0.0) -> None:
        """给 toks 里每个单位写入 start / end（绝对秒）。"""
        han = [i for i, t in enumerate(toks) if _HAN.fullmatch(t["u"])]
        if han:
            text = " ".join(toks[i]["u"] for i in han)
            res = self.m.generate(input=(y.astype(np.float32), text), data_type=("sound", "text"),
                                  disable_pbar=True)[0]
            ts = res.get("timestamp") or []
            if len(ts) == len(han):
                for i, (a, b) in zip(han, ts):
                    toks[i]["start"], toks[i]["end"] = t0 + a / 1000, t0 + b / 1000
        # 没对上的单位（非中文、或对齐失败）按前后已知时间插值
        idx = np.arange(len(toks))
        known = np.array(["start" in t for t in toks])
        if known.sum() == 0:
            dur = len(y) / SR
            for i, t in enumerate(toks):
                t["start"] = t0 + dur * i / max(1, len(toks))
                t["end"] = t0 + dur * (i + 1) / max(1, len(toks))
                t["aligned"] = False
            return
        st = np.interp(idx, idx[known], [toks[i]["start"] for i in idx[known]])
        en = np.interp(idx, idx[known], [toks[i]["end"] for i in idx[known]])
        for i, t in enumerate(toks):
            t["aligned"] = bool(known[i])
            if not known[i]:
                t["start"], t["end"] = float(st[i]), float(max(en[i], st[i]))


def speaker_at(segments, t: float) -> str | None:
    """t 时刻的说话人：落在某段内取该段；都不在就取最近的段（距离 > 1.5 s 时返回 None）。"""
    best, dist = None, 1e9
    for s in segments:
        if s.start <= t <= s.end:
            return s.label
        d = min(abs(t - s.start), abs(t - s.end))
        if d < dist:
            best, dist = s.label, d
    return best if dist <= 1.5 else None


def build_sentences(toks: list[dict], segments, gap: float = 1.0, max_len: float = 20.0) -> list[dict]:
    """按说话人切换、句末标点、长停顿（> gap 秒）和最长时长把单位串分成句子。"""
    for t in toks:
        t["spk"] = speaker_at(segments, (t["start"] + t["end"]) / 2)
    # 说话人缺失的单位跟随前一个（开头的跟随后一个）
    last = None
    for t in toks:
        if t["spk"] is None:
            t["spk"] = last
        last = t["spk"] or last
    nxt = None
    for t in reversed(toks):
        if t["spk"] is None:
            t["spk"] = nxt
        nxt = t["spk"] or nxt
    sents, cur = [], []
    for i, t in enumerate(toks):
        if cur and (t["spk"] != cur[-1]["spk"] or t["start"] - cur[-1]["end"] > gap
                    or t["end"] - cur[0]["start"] > max_len):
            sents.append(cur)
            cur = []
        cur.append(t)
        if any(c in SENT_END for c in t["p"]):
            sents.append(cur)
            cur = []
    if cur:
        sents.append(cur)
    out = []
    for s in sents:
        text = ""
        for t in s:
            if text and re.match(r"[A-Za-z\d]", t["u"]) and re.search(r"[A-Za-z\d]$", text):
                text += " "
            text += t["u"] + t["p"]
        out.append({"speaker": s[0]["spk"] or "unknown", "start": s[0]["start"], "end": s[-1]["end"],
                    "text": text, "units": [t["u"].lower() for t in s],
                    "unit_times": [round(t["start"], 2) for t in s],
                    "aligned_ratio": round(float(np.mean([t["aligned"] for t in s])), 2)})
    return out
