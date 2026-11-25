"""第 1 步：对齐与分段。

用 v4（或任意方法）的分段结果，把每个说话人分轨和混合录音对齐，得到"谁在什么时候说话"的列表。
- 同一说话人相邻、间隔很短的段合并成一句（utterance）
- 太长的句子在低能量处切开（ASR 一次处理不超过 max_len 秒）
- 与其他说话人时间上重叠，或 pyannote 判为重叠的，单独标记 overlap
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..audio import SR, frame_rms_db


@dataclass
class Utterance:
    id: str
    speaker: str
    start: float
    end: float
    level_db: float = 0.0            # 原始混音中的有效电平
    overlap: bool = False
    overlap_with: list = field(default_factory=list)   # [(speaker, 重叠秒数)]
    overlap_ratio: float | None = None                 # pyannote 重叠帧比例（v4/v5）
    # 第 2 步起逐步填充
    asr: dict = field(default_factory=dict)
    labels: dict = field(default_factory=dict)
    directions: dict = field(default_factory=dict)

    @property
    def dur(self):
        return self.end - self.start

    def to_dict(self):
        return {"id": self.id, "speaker": self.speaker, "start": round(self.start, 2), "end": round(self.end, 2),
                "level_db": round(self.level_db, 1), "overlap": self.overlap,
                "overlap_with": [[s, round(t, 2)] for s, t in self.overlap_with],
                "overlap_ratio": None if self.overlap_ratio is None else round(self.overlap_ratio, 2),
                "asr": self.asr, "labels": self.labels, "directions": self.directions}


def _split_long(x, s, e, max_len, min_len=3.0):
    """在 [s, e] 内按最低能量点递归切分，直到每段 ≤ max_len 秒。"""
    if e - s <= max_len:
        return [(s, e)]
    a, b = int(s * SR), int(e * SR)
    lv = frame_rms_db(x[a:b])
    lo, hi = int(min_len / 0.01), len(lv) - int(min_len / 0.01)
    if hi <= lo:
        mid = (s + e) / 2
    else:
        sm = np.convolve(lv, np.ones(20) / 20, mode="same")        # 200 ms 平滑
        mid = s + (lo + int(np.argmin(sm[lo:hi]))) * 0.01
    return _split_long(x, s, mid, max_len, min_len) + _split_long(x, mid, e, max_len, min_len)


def build(segments, tracks: dict, merge_gap: float = 0.35, max_len: float = 20.0, min_dur: float = 0.25,
          overlap_thr: float = 0.3) -> list[Utterance]:
    """segments: [Segment(start, end, label, level_db, gain_db, overlap)]；tracks: {说话人: 与原始等长的分轨}。"""
    by_sp = {}
    for s in sorted(segments, key=lambda s: s.start):
        if s.end - s.start < min_dur:
            continue
        cur = by_sp.setdefault(s.label, [])
        if cur and s.start - cur[-1][1] <= merge_gap:
            p = cur[-1]
            w0, w1 = p[1] - p[0], s.end - s.start
            ov = [v for v in (p[3], s.overlap) if v is not None]
            cur[-1] = (p[0], max(p[1], s.end), (p[2] * w0 + s.level_db * w1) / (w0 + w1), max(ov) if ov else None)
        else:
            cur.append((s.start, s.end, s.level_db, s.overlap))
    items = []
    for sp, lst in by_sp.items():
        y = tracks.get(sp)
        for st, en, lv, ov in lst:
            parts = _split_long(y, st, en, max_len) if y is not None else [(st, en)]
            for a, b in parts:
                items.append((a, b, sp, lv, ov))
    items.sort(key=lambda t: (t[0], t[1]))
    utts = [Utterance(f"u{i + 1:03d}", sp, a, b, float(lv), overlap_ratio=ov) for i, (a, b, sp, lv, ov) in enumerate(items)]
    for u in utts:
        for v in utts:
            if v is u or v.speaker == u.speaker:
                continue
            t = min(u.end, v.end) - max(u.start, v.start)
            if t > 0.15:
                u.overlap_with.append((v.speaker, t))
        u.overlap = bool(u.overlap_with) or (u.overlap_ratio is not None and u.overlap_ratio >= overlap_thr)
    return utts


def clip(track: np.ndarray, u: Utterance, pad: float = 0.12, target_db: float = -23.0) -> np.ndarray:
    """取出该句在自己分轨上的音频，并归一到统一电平（只影响识别输入，不影响任何输出音频）。"""
    a, b = max(0, int((u.start - pad) * SR)), min(len(track), int((u.end + pad) * SR))
    y = track[a:b].astype(np.float32)
    if len(y) == 0:
        return y
    lv = frame_rms_db(y)
    loud = np.sort(lv)[-max(1, int(len(lv) * 0.4)):]
    eff = 10 * np.log10(np.mean(10 ** (loud / 10)) + 1e-12)
    g = 10 ** (np.clip(target_db - eff, -20, 40) / 20)
    y = y * g
    pk = np.max(np.abs(y))
    return y / pk * 0.95 if pk > 0.95 else y
