"""第 3 步：给每句打标签——情绪、韵律、声学事件。每个标签都带时间和置信度，可回溯。

- 情绪：emotion2vec+（装了 funasr 时，给出类别与概率）；否则用 SenseVoice 的情绪标签（无概率，conf=None）
- 韵律：从音频直接算——语速（字/秒）、响度（相对本人平时）、音高变化（句尾升降、起伏）、句内停顿、回应间隔/插话
  再与该说话人自己的中位数比较，翻译成"语速快""声音放低""迟疑，停顿 1.2 s"这类描述
- 事件：SenseVoice 的事件标签（笑、咳嗽、哭、掌声、背景音乐等）
"""
from __future__ import annotations

import numpy as np

from ..audio import SR, frame_rms_db

SV_EMOTION = {"HAPPY": "开心", "SAD": "低落", "ANGRY": "生气", "NEUTRAL": "平静", "FEARFUL": "紧张",
              "DISGUSTED": "厌烦", "SURPRISED": "惊讶"}
SV_EVENT = {"Laughter": "笑", "Cry": "哭腔", "Cough": "咳嗽", "Sneeze": "打喷嚏", "Applause": "掌声",
            "BGM": "背景音乐", "Breath": "呼吸声"}
E2V = {"angry": "生气", "disgusted": "厌烦", "fearful": "紧张", "happy": "开心", "neutral": "平静",
       "sad": "低落", "surprised": "惊讶", "other": None, "<unk>": None}


def _conf(margin, scale):
    return round(float(np.clip(abs(margin) / scale, 0.3, 1.0)), 2)


class Emotion2Vec:
    """可选：emotion2vec+（FunASR）。需要 pip install funasr torch，首次使用从 ModelScope 下载模型。"""

    def __init__(self, model="iic/emotion2vec_plus_base", model_dir=None, allow_download=False):
        """优先用模型目录下的 emotion2vec_plus_base/（含 model.pt）；allow_download=True 时才从 ModelScope 下载。"""
        from ..models import model_dir as _md
        local = _md(model_dir) / model.split("/")[-1]
        if (local / "model.pt").exists():
            src = str(local)
        elif allow_download:
            src = model
        else:
            raise FileNotFoundError(f"缺少 emotion2vec 模型目录 {local}（ModelScope：{model}）")
        from funasr import AutoModel
        self.m = AutoModel(model=src, disable_update=True, log_level="ERROR")
        self.name = model

    def __call__(self, y):
        r = self.m.generate(y, granularity="utterance", extract_embedding=False, disable_pbar=True)[0]
        lab = [str(s).split("/")[-1].strip().lower() for s in r["labels"]]
        sc = np.asarray(r["scores"], dtype=float)
        i = int(np.argmax(sc))
        return E2V.get(lab[i]), float(sc[i]), {E2V.get(l) or l: round(float(s), 3) for l, s in zip(lab, sc)}


def prosody(y: np.ndarray, t0: float, n_units: int, unit_times=None, pitch: bool = True) -> dict:
    """y：本句音频（未归一化的分轨片段）；t0：起点绝对时间。"""
    lv = frame_rms_db(y)
    if len(lv) < 5:
        return {}
    hi = np.percentile(lv, 90)
    thr = max(np.percentile(lv, 10) + 6, hi - 22)
    sp = lv > thr
    idx = np.flatnonzero(sp)
    if len(idx) == 0:
        return {}
    first, last = idx[0], idx[-1]
    # 句内停顿（≥ 0.5 s 的低能量区间）
    pauses, run = [], None
    for k in range(first, last + 1):
        if not sp[k]:
            run = k if run is None else run
        elif run is not None:
            if (k - run) * 0.01 >= 0.5:
                pauses.append((t0 + run * 0.01, (k - run) * 0.01))
            run = None
    active = (last - first + 1) * 0.01 - sum(d for _, d in pauses)
    rate = n_units / active if active > 0.3 else None
    seg = lv[first:last + 1]
    n3 = max(1, len(seg) // 3)
    energy = lambda a: 10 * np.log10(np.mean(10 ** (np.sort(a)[-max(1, len(a) // 2):] / 10)) + 1e-12)
    trend = energy(seg[-n3:]) - energy(seg[:n3]) if len(seg) >= 30 else None
    out = {"active_s": round(active, 2), "rate_ups": None if rate is None else round(rate, 2),
           "pauses": [{"t": round(t, 2), "dur": round(d, 2)} for t, d in pauses],
           "loudness_trend_db": None if trend is None else round(float(trend), 1)}
    if pitch and len(y) > int(0.4 * SR):
        import librosa
        f0, vflag, _ = librosa.pyin(y.astype(np.float32), fmin=70, fmax=450, sr=SR, frame_length=1024,
                                    hop_length=160, center=True)
        f0 = np.where(vflag, f0, np.nan)
        v = f0[~np.isnan(f0)]
        if len(v) >= 10:
            st = 12 * np.log2(v / np.median(v))
            out["f0_median_hz"] = round(float(np.median(v)), 1)
            out["pitch_range_st"] = round(float(np.percentile(st, 90) - np.percentile(st, 10)), 1)
            tail_idx = np.flatnonzero(~np.isnan(f0))
            tail = f0[tail_idx[tail_idx >= tail_idx[-1] - 40]]       # 最后约 0.4 s 的浊音
            if len(tail) >= 5:
                out["end_slope_st"] = round(float(12 * np.log2(np.median(tail[-5:]) / np.median(v))), 1)
    return out


def describe(utts, speakers_stats: dict) -> None:
    """把数值韵律变成文字描述（相对该说话人自己的平时水平），写入 u.labels["descriptors"]。"""
    prev = None
    for u in utts:
        p = u.labels.get("prosody") or {}
        st = speakers_stats.get(u.speaker, {})
        ds = []
        r, r0 = p.get("rate_ups"), st.get("rate_ups")
        if r is not None and p.get("active_s", 0) >= 0.8:
            if r0 and st.get("n", 0) >= 3:
                q = r / r0
                if q >= 1.25:
                    ds.append(("语速快", u.start, _conf(q - 1, 0.6), "rate"))
                elif q <= 0.78:
                    ds.append(("语速慢", u.start, _conf(1 - q, 0.5), "rate"))
            elif r >= 6.5:
                ds.append(("语速快", u.start, _conf(r - 5, 3), "rate"))
            elif r <= 2.8:
                ds.append(("语速慢", u.start, _conf(4 - r, 2.5), "rate"))
        l0 = st.get("level_db")
        if l0 is not None and st.get("n", 0) >= 3:
            dl = u.level_db - l0
            if dl >= 5:
                ds.append(("声音提高", u.start, _conf(dl, 10), "loudness"))
            elif dl <= -6:
                ds.append(("声音放低", u.start, _conf(dl, 12), "loudness"))
        tr = p.get("loudness_trend_db")
        if tr is not None and tr <= -9:
            ds.append(("越说越小声", u.end, _conf(tr, 15), "loudness"))
        es = p.get("end_slope_st")
        if es is not None:
            if es >= 3:
                ds.append(("句尾上扬", u.end, _conf(es, 6), "pitch"))
            elif es <= -4.5:
                ds.append(("句尾下沉", u.end, _conf(es, 8), "pitch"))
        pr = p.get("pitch_range_st")
        if pr is not None:
            if pr >= 10:
                ds.append(("语调起伏大", u.start, _conf(pr - 6, 8), "pitch"))
            elif pr <= 2.5 and u.dur >= 2:
                ds.append(("语调平", u.start, _conf(4 - pr, 3), "pitch"))
        for ps in p.get("pauses", []):
            if ps["dur"] >= 0.8:
                ds.append((f"迟疑，停顿 {ps['dur']:.1f} s", ps["t"], _conf(ps["dur"], 2), "pause"))
        if prev is not None and prev.speaker != u.speaker:
            gap = u.start - prev.end
            if gap <= -0.3:
                ds.append(("插话", u.start, _conf(gap, 1.0), "turn"))
            elif gap >= 2.0:
                ds.append((f"隔了 {gap:.1f} s 才接话", u.start, _conf(gap, 4), "turn"))
            u.labels["gap_before_s"] = round(gap, 2)
        u.labels["descriptors"] = [{"text": t, "t": round(tt, 2), "conf": c, "kind": k} for t, tt, c, k in ds]
        prev = u


def speaker_stats(utts) -> dict:
    out = {}
    for sp in {u.speaker for u in utts}:
        us = [u for u in utts if u.speaker == sp and not u.asr.get("empty")]
        rates = [u.labels["prosody"]["rate_ups"] for u in us
                 if (u.labels.get("prosody") or {}).get("rate_ups") and u.labels["prosody"]["active_s"] >= 0.8]
        out[sp] = {"n": len(us), "rate_ups": float(np.median(rates)) if rates else None,
                   "level_db": float(np.median([u.level_db for u in us])) if us else None}
    return out


def emotion_and_events(u, e2v=None, y=None) -> None:
    a = u.asr
    if e2v is not None and y is not None and len(y) >= int(0.5 * SR):
        lab, p, dist = e2v(y)
        u.labels["emotion"] = {"label": lab, "conf": round(p, 3), "source": e2v.name, "dist": dist,
                               "t": round(u.start, 2)}
    else:
        lab = SV_EMOTION.get(a.get("sv_emotion", ""))
        u.labels["emotion"] = {"label": lab, "conf": None, "source": "sensevoice（无概率）", "t": round(u.start, 2)}
    ev = SV_EVENT.get(a.get("sv_event", ""))
    u.labels["events"] = [{"label": ev, "conf": None, "source": "sensevoice", "t": round(u.start, 2)}] if ev else []
