"""方案 B（F5）：原声和 v3 各走千问与豆包，豆包同时听两轨裁决。"""
from __future__ import annotations

import io
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf

from ..audio import SR, load_audio
from ..pipeline import Pipeline, quiet
from ..privacy import private_paths, real_upload_allowed
from ..result import read_segments
from ..transcribe import Transcript, verify
from ..transcribe.asr import units
from ..transcribe.timeline import Utterance
from .client import Client, PlanBError
from .recognize import recognize

__all__ = ["PlanBConfig", "PlanBError", "transcribe_b"]


@dataclass(frozen=True)
class PlanBConfig:
    ark_model: str = "doubao-seed-2-1-lite-260915"
    asr_model: str = "qwen-audio-3.1-asr-flash"
    chunk: float = 35.0
    workers: int = 4
    timeout: float = 240.0
    retries: int = 2

    def __post_init__(self):
        if not self.ark_model.strip() or not self.asr_model.strip():
            raise ValueError("模型名不能为空")
        if not math.isfinite(self.chunk) or self.chunk < 1:
            raise ValueError("chunk 至少 1 秒且必须是有限数")
        if not 1 <= self.workers <= 4:
            raise ValueError("workers 范围为 1 到 4")
        if not math.isfinite(self.timeout) or self.timeout <= 0 or not 0 <= self.retries <= 5:
            raise ValueError("timeout 必须为正有限数，retries 范围为 0 到 5")


def _cuts(segments, duration, chunk):
    """按与 F5 实验相同的规则，在窗口后 45% 内选最大的静音间隙。"""
    start = 0.0
    while duration - start > chunk:
        lo, hi = start + chunk * 0.55, start + chunk
        previous = 0.0
        gaps = []
        for a, b, _ in segments:
            mid = (a + previous) / 2
            if a > previous and lo <= mid <= hi:
                gaps.append((a - previous, mid))
            previous = max(previous, b)
        end = max(gaps)[1] if gaps else hi
        yield start, end
        start = end
    yield start, duration


def _sources(src, tracks_dir):
    paths = [Path(src)]
    if tracks_dir is not None:
        prefix = Path(tracks_dir) / paths[0].stem
        paths.extend(Path(str(prefix) + suffix) for suffix in ("_balanced.wav", "_segments.csv"))
    return paths


def _prepare(paths, model_dir, log):
    raw = load_audio(paths[0])
    if len(raw) < SR or not np.isfinite(raw).all():
        raise PlanBError("原始录音须至少 1 秒且采样值有效")
    if len(paths) == 1:
        result = Pipeline(method="v3", model_dir=model_dir, log=log)(raw, SR)
        # 使用与 process 一致的 PCM_16 量化；手工取整的细微差异会导致 MP3 缓存失效。
        with io.BytesIO() as buffer:
            sf.write(buffer, np.clip(result.balanced, -1, 1).astype("float32"), SR, format="WAV", subtype="PCM_16")
            buffer.seek(0)
            balanced, _ = sf.read(buffer, dtype="float32")
        segments = result.segments
    else:
        info = paths[1].with_name(paths[0].stem + "_result.json")
        if info.exists() and json.loads(info.read_text(encoding="utf-8-sig")).get("method") != "v3":
            raise PlanBError("--tracks-dir 必须来自 process -m v3")
        balanced = load_audio(paths[1])
        segments = read_segments(paths[2])
    if len(raw) != len(balanced) or not np.isfinite(balanced).all():
        raise PlanBError("v3 调音须与原声等长且采样值有效")
    segs = [(round(s.start, 2), round(s.end, 2), s.label) for s in segments]
    if any(not 0 <= a < b <= len(raw) / SR + 0.05 for a, b, _ in segs):
        raise PlanBError("分段表时间超出录音或顺序无效")
    return raw, balanced, sorted(segs, key=lambda s: s[0])


def _stamp(seconds):
    minutes, tenths = divmod(round(seconds * 10), 600)
    return f"{minutes:02d}:{tenths / 10:04.1f}"


def _transcript(name, final, meta):
    utterances = []
    lines = [f"# 方案 B · {name}", "",
             "> 原声与 v3 调音分别由千问和豆包识别，豆包复听定稿。说话人、数字和存疑内容请回听核实。", ""]
    for idx, row in enumerate(sorted(final, key=lambda r: r["start"]), 1):
        text = row["text"]
        u = Utterance(f"u{idx:03d}", row["speaker"], row["start"], row["end"])
        u.asr = {"text": text, "units": units(text), "chunk": row["chunk"], "primary_name": "豆包复听"}
        utterances.append(u)
        lines.append(f"`{_stamp(u.start)}–{_stamp(u.end)}` **{u.speaker}**　「{text}」 <!-- {u.id} -->")
        lines.append("")
    markdown = "\n".join(lines)
    return Transcript(name, utterances, {}, [], {"composer": "plan-b"}, markdown,
                      verify(markdown, utterances), meta)


def transcribe_b(src, *, cache_dir, config: PlanBConfig | None = None, tracks_dir=None,
                 model_dir=None, allow_cloud=False, allow_real_upload=False,
                 cache_only=False, log=quiet) -> Transcript:
    """每个块最多并行四路，再复听一次。必须显式选择云端或只读缓存。"""
    config = config or PlanBConfig()
    if bool(allow_cloud) == bool(cache_only):
        raise PlanBError("请明确选择 --allow-cloud 上传或 --cache-only 仅离线回放")
    paths = _sources(src, tracks_dir)
    if allow_cloud and private_paths(paths) and not (allow_real_upload or real_upload_allowed()):
        raise PlanBError("拒绝上传实采录音，仅获录音所有者同意时可加 --allow-real-upload")
    client = Client(Path(cache_dir), cache_only=cache_only, timeout=config.timeout, retries=config.retries)
    start_time = time.monotonic()
    raw, balanced, segments = _prepare(paths, model_dir, log)
    bounds = list(_cuts(segments, len(raw) / SR, config.chunk))
    log(f"[方案 B] {len(bounds)} 块，{'仅缓存' if cache_only else '允许上传原声和调音'}")
    final, chunks = [], []
    with ThreadPoolExecutor(config.workers) as pool:
        for idx, (start, end) in enumerate(bounds, 1):
            duration = end - start
            sl = slice(int(start * SR), int(end * SR))
            local = [(max(a - start, 0), min(b - start, duration), sp)
                     for a, b, sp in segments if b > start and a < end]
            log(f"[方案 B] {idx}/{len(bounds)}  {_stamp(start)}–{_stamp(end)}")
            try:
                candidates, result = recognize(client, pool, config, raw[sl], balanced[sl], local, duration)
            except PlanBError as exc:
                raise PlanBError(f"第 {idx} 块（{_stamp(start)}）{exc}") from exc
            chunks.append({"index": idx, "start": start, "end": end, "candidates": candidates,
                           "utterance_count": len(result)})
            for row in result:
                # 与历史 F5 一致，先将相对时间保留两位，再加全局偏移。
                a = round(max(0, float(row["start"])), 2)
                b = round(min(duration, float(row["end"])), 2)
                final.append({"start": round(start + a, 2), "end": round(start + b, 2),
                              "speaker": row["speaker"], "text": row["text"].strip(), "chunk": idx})
    meta = {"framework": "F5", "asr_mode": "plan-b", "separation": "v3",
            "models": {"ark": config.ark_model, "asr": config.asr_model},
            "chunk_seconds": config.chunk, "chunks": chunks, "cache_hits": client.hits,
            "http_requests": client.requests, "seconds": round(time.monotonic() - start_time, 2)}
    return _transcript(paths[0].stem, final, meta)
