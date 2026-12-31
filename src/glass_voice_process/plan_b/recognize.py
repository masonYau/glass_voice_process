"""F5 请求格式。候选和裁决共用切点，所有时间暂以当前块起点为零。"""
from __future__ import annotations

import base64
import io
import json
import math
import re

import soundfile as sf

from ..audio import SR
from .client import ARK, DASH, Client, PlanBError
from .prompts import EXTRA_AUDIO, FUSE, LISTEN


def mp3(samples) -> str:
    buffer = io.BytesIO()
    try:
        sf.write(buffer, samples, SR, format="MP3")
    except (ValueError, RuntimeError, TypeError) as exc:
        raise PlanBError("MP3 编码失败，请检查 soundfile 和 libsndfile 的 MP3 支持") from exc
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def _time(value) -> float:
    t = float(value)
    if not math.isfinite(t):
        raise ValueError("非有限时间戳")
    return t


def _parse_ark(response):
    choice = response["choices"][0]
    if choice.get("finish_reason") not in (None, "stop"):
        raise PlanBError("豆包未正常完成输出，请缩短 --chunk 后重试")
    raw = choice["message"]["content"].strip()
    raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.I)
    value = json.loads(raw)
    rows = value["utterances"] if isinstance(value, dict) else value
    if not isinstance(rows, list):
        raise ValueError("缺少句子列表")
    for row in rows:
        if not isinstance(row["text"], str) or not row["text"].strip():
            raise ValueError("无效句子")
        if not re.fullmatch(r"佩戴者|对话者\d+|背景声", row["speaker"]):
            raise ValueError("无效说话人")
        if _time(row["start"]) >= _time(row["end"]):
            raise ValueError("无效时间区间")
    return rows


def listen(client: Client, model, audios, prompt, *, duration=None):
    content = [{"type": "input_audio", "input_audio": {"data": a, "format": "mp3"}} for a in audios]
    body = {"model": model, "max_tokens": 8000, "temperature": 0.1, "thinking": {"type": "disabled"},
            "messages": [{"role": "user", "content": content + [{"type": "text", "text": prompt}]}]}

    def parse(response):
        rows = _parse_ark(response)
        # 原始候选允许时间漂移，保留原值供复核。仅对最终裁决强制检查时间边界。
        if duration is not None and any(float(u["start"]) >= duration or float(u["end"]) <= 0 for u in rows):
            raise PlanBError("豆包返回了完全超出当前块的句子")
        return rows

    return client.call(ARK, body, parse)


def _parse_qwen(response):
    output = response["output"]
    sentence = output["sentence"]
    if sentence is None and output.get("text") == "":
        return []
    words = sentence["words"]
    if not isinstance(words, list) or (not words and (sentence.get("text") or output.get("text"))):
        raise ValueError("千问缺少词级时间")
    rows, text = [], ""
    for idx, w in enumerate(words):
        if not text:
            start = _time(w["begin_time"]) / 1000
        end = _time(w["end_time"]) / 1000
        token = w["text"] + (w.get("punctuation") or "")
        text += token
        if (idx + 1 == len(words) or re.search(r"[。？！?!]$", token)
                or _time(words[idx + 1]["begin_time"]) / 1000 - end > 0.8):
            rows.append({"start": start, "end": end, "speaker": "", "text": text})
            text = ""
    return rows


def qwen(client: Client, model, audio):
    data = "data:audio/mpeg;base64," + audio
    body = {"model": model, "input": {"messages": [{"role": "user", "content": [
        {"type": "input_audio", "input_audio": {"data": data}}]}]},
        "parameters": {"format": "mp3", "sample_rate": str(SR), "keep_dialect": True}}
    return client.call(DASH, body, _parse_qwen)


def _format(rows):
    return "\n".join(f"[{float(u['start']):.1f}-{float(u['end']):.1f}] "
                     + (f"{u['speaker']}：" if u["speaker"] else "") + u["text"]
                     for u in rows) or "（没有识别到内容）"


def recognize(client, pool, config, raw, balanced, segments, duration):
    audio = {"原声": mp3(raw), "调音": mp3(balanced)}
    prompt = LISTEN.format(dur=duration)
    tasks = {}
    for name, data in audio.items():
        tasks["千问" + name] = pool.submit(qwen, client, config.asr_model, data)
        tasks["豆包" + name] = pool.submit(listen, client, config.ark_model, [data], prompt)
    candidates = {}
    for name, task in tasks.items():
        try:
            candidates[name] = task.result()
        except PlanBError as exc:
            raise PlanBError(f"{name}失败：{exc}") from exc

    # 固定候选顺序，与历史 F5 相同，不依赖并发返回顺序。
    cands = "\n\n".join(f"〔{name}〕\n" + _format(candidates[name])
                          for name in ("豆包原声", "豆包调音", "千问原声", "千问调音"))
    segs = "\n".join(f"{x:.1f}-{y:.1f} {sp}" for x, y, sp in segments) or "（没有检测到语音）"
    prompt = FUSE.format(dur=duration, segs=segs, cands=cands, extra=EXTRA_AUDIO)
    try:
        final = listen(client, config.ark_model, [audio["原声"], audio["调音"]], prompt, duration=duration)
    except PlanBError as exc:
        raise PlanBError(f"豆包复核失败：{exc}") from exc
    return candidates, final
