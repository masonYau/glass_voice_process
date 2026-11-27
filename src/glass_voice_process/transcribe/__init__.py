"""对话转写：精确保留原话，并加场景 / 情绪 / 语气的舞台说明。

六步：
  1 对齐与分段   timeline   用 v4 的时间线把每人分轨与混音对齐，得到谁何时说话，重叠单独标记
  2 逐句转写     asr        每句用本人分轨送 Paraformer-zh（原话 + 逐字时间），SenseVoice 交叉校验，不一致处标"不确定"
  3 每句标签     labels     情绪（emotion2vec+ 或 SenseVoice）、韵律（语速/响度/音高/停顿/插话）、事件（笑、咳嗽…）
  4 场景         scene      CED 在混音 10 s 窗上打声音标签 → 场景；距离 + 轮流说话 → 交谈对象 / 旁人
  5 组稿         compose    作者（规则 / 本机大模型 / Omni）只写舞台说明，程序原样填入原话
  6 校验         verify     从写出的稿子取回原话，与第 2 步逐字比对，保留不确定标记供人工复核

原则：原话只来自语音识别；大模型只加说明；每个标签都带时间和置信度。全部本机离线运行。

    from glass_voice_process.transcribe import Transcriber
    t = Transcriber()                              # composer="rules"（默认）/ "openai" / "transformers" / "omni"
    r = t("input.wav")                             # 先跑 v4 分离；或 t("input.wav", tracks_dir="outputs")
    r.save("outputs_tx", "input")                  # _transcript.md / _transcript.json / _verify.json
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..audio import load_audio
from . import compose as _compose
from . import labels as _labels
from . import timeline as _timeline
from .verify import verify

__all__ = ["Transcriber", "Transcript", "verify", "load_v4_outputs"]


@dataclass
class Transcript:
    name: str
    utterances: list
    roles: dict
    scenes: list
    compose_info: dict
    markdown: str
    check: dict
    meta: dict = field(default_factory=dict)

    def to_dict(self):
        return {"name": self.name, "meta": self.meta, "roles": self.roles, "scenes": self.scenes,
                "compose": self.compose_info, "verify": self.check,
                "utterances": [u.to_dict() for u in self.utterances]}

    def save(self, out_dir, name=None) -> dict:
        d = Path(out_dir)
        d.mkdir(parents=True, exist_ok=True)
        n = name or self.name
        f = {"markdown": d / f"{n}_transcript.md", "json": d / f"{n}_transcript.json", "verify": d / f"{n}_verify.json"}
        f["markdown"].write_text(self.markdown, encoding="utf-8")
        # 稿子写到磁盘后再从磁盘读回来校验一次
        self.check = verify(f["markdown"].read_text(encoding="utf-8"), self.utterances)
        f["json"].write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=1, default=float), encoding="utf-8")
        f["verify"].write_text(json.dumps(self.check, ensure_ascii=False, indent=1), encoding="utf-8")
        return f


def load_v4_outputs(tracks_dir, stem):
    """读取 `glass-voice process` 的输出：{stem}_segments.csv 和 {stem}_{说话人}.wav。"""
    from ..result import read_segments
    d = Path(tracks_dir)
    segs = read_segments(d / f"{stem}_segments.csv")
    tracks = {}
    for sp in {s.label for s in segs}:
        p = d / f"{stem}_{sp}.wav"
        if not p.exists():
            raise FileNotFoundError(f"缺少分轨 {p}（处理时不要加 --no-tracks）")
        tracks[sp] = load_audio(p)
    return segs, tracks


ASR_INPUTS = ("track", "mix", "light", "gtcrn", "dpdfnet")
PRESETS = {"best": ("track", "mix", "light"), "enhance": ("track", "mix", "light", "gtcrn", "dpdfnet")}


def parse_asr_input(spec: str) -> tuple:
    """"best" / "enhance" / 单个名称 / 逗号分隔的组合，如 "mix,gtcrn"。"""
    modes = PRESETS.get(spec) or tuple(m.strip() for m in spec.split(",") if m.strip())
    bad = [m for m in modes if m not in ASR_INPUTS]
    if not modes or bad:
        raise ValueError(f"asr_input 无效：{spec}（可选 {', '.join(ASR_INPUTS)}，或预设 {', '.join(PRESETS)}）")
    return modes


class _Enhancer:
    """sherpa-onnx 语音增强（GTCRN / DPDFNet），模型放在模型目录的 speech_enhancement/ 下。"""
    FILES = {"gtcrn": "gtcrn_simple.onnx", "dpdfnet": "dpdfnet2.onnx"}

    def __init__(self, kind, model_dir=None, num_threads=4):
        import sherpa_onnx as so

        from ..models import model_dir as _md
        f = _md(model_dir) / "speech_enhancement" / self.FILES[kind]
        if not f.exists():
            raise FileNotFoundError(f"缺少增强模型 {f}（glass-voice download-models --only {kind}）")
        if kind == "gtcrn":
            cfg = so.OfflineSpeechDenoiserGtcrnModelConfig(model=str(f))
        else:
            cfg = so.OfflineSpeechDenoiserDpdfNetModelConfig(model=str(f))
        mc = so.OfflineSpeechDenoiserModelConfig(**{kind: cfg}, num_threads=num_threads)
        self.d = so.OfflineSpeechDenoiser(so.OfflineSpeechDenoiserConfig(model=mc))

    def __call__(self, y):
        if len(y) < 1600:
            return y
        r = self.d(y.astype(np.float32), 16000)
        out = np.asarray(r.samples, dtype=np.float32)
        out = np.pad(out, (0, max(0, len(y) - len(out))))[:len(y)]
        pk = np.max(np.abs(out))
        return out / pk * 0.95 if pk > 0.95 else out


class _Inputs:
    """为每句生成各种候选输入音频。增强候选 = 原始混音片段（已归一）再过增强模型；默认只用于对话者。"""

    def __init__(self, x, tracks, modes, model_dir=None, enhance_partner_only=True, enhancers=None):
        self.x, self.tracks, self.modes, self.epo = x, tracks, modes, enhance_partner_only
        self.light = None
        if "light" in modes:
            from scipy.signal import butter, sosfiltfilt

            from ..denoise import denoise
            hp = sosfiltfilt(butter(4, 80, "highpass", fs=16000, output="sos"), x).astype(np.float32)
            self.light = denoise(hp, strength=0.5).astype(np.float32)
        self.enh = enhancers or {}

    def __call__(self, u) -> dict:
        out = {}
        mix_clip = None
        for m in self.modes:
            if m == "track":
                out[m] = _timeline.clip(self.tracks[u.speaker], u)
            elif m == "mix":
                out[m] = mix_clip = _timeline.clip(self.x, u)
            elif m == "light":
                out[m] = _timeline.clip(self.light, u)
            elif m in self.enh and not (self.epo and u.speaker == "wearer"):
                if mix_clip is None:
                    mix_clip = _timeline.clip(self.x, u)
                out[m] = self.enh[m](mix_clip)
        if not out:     # 例如只选了增强、而这句是佩戴者
            out["mix"] = _timeline.clip(self.x, u)
        return out


def _pick_input(results: dict) -> str:
    """取两个模型一致率最高的输入；空结果只在全部为空时才选；字数明显少于其他候选（< 70%）的不选，
    避免"两边都没听出来所以一致"。一致率相同时按 track > light > mix 的顺序。"""
    if len(results) == 1:
        return next(iter(results))
    n = {k: len(r.get("units", [])) for k, r in results.items()}
    top = max(n.values())
    if top == 0:
        return "track" if "track" in results else next(iter(results))
    ok = [k for k in results if n[k] > 0 and n[k] >= 0.7 * top]
    order = {"track": 0, "light": 1, "mix": 2, "gtcrn": 3, "dpdfnet": 4}
    return max(ok, key=lambda k: (results[k].get("agreement", 0), -order.get(k, 9)))


class Transcriber:
    def __init__(self, model_dir=None, method="v4", composer="rules", composer_kw=None, emotion="auto",
                 punct="auto", num_threads=4, scene=True, pitch=True, max_len=20.0, asr_input="best",
                 enhance_partner_only=True, log=print,
                 **sep_params):
        """asr_input：送进识别的音频——track（v4 分轨）/ mix（原始混音）/ light（原始混音轻度降噪）/
        gtcrn / dpdfnet（原始混音片段过语音增强，默认只用于对话者）/ 逗号组合 /
        预设 best（默认：track,mix,light）、enhance（再加 gtcrn,dpdfnet）。多种时每句取两个模型最一致的一种；
        原话仍只来自识别结果。"""
        self.asr_input = asr_input
        self.modes = parse_asr_input(asr_input)
        self.enhancers = {k: _Enhancer(k, model_dir, num_threads) for k in self.modes if k in _Enhancer.FILES}
        self.enhance_partner_only = enhance_partner_only
        from .asr import ASR
        self.log, self.method, self.model_dir, self.sep_params = log, method, model_dir, sep_params
        self.asr = ASR(model_dir, num_threads=num_threads, punct=punct, log=log)
        self.scene = None
        if scene:
            from .scene import SceneTagger
            self.scene = SceneTagger(model_dir, num_threads=num_threads)
        self.e2v = None
        if emotion in ("auto", "emotion2vec"):
            try:
                self.e2v = _labels.Emotion2Vec(model_dir=model_dir)
            except Exception as e:  # noqa: BLE001
                if emotion == "emotion2vec":
                    raise
                log(f"[transcribe] 未启用 emotion2vec（{type(e).__name__}），情绪用 SenseVoice 标签")
        self.llm = _compose.make_composer(composer, **(composer_kw or {}))
        self.composer = composer
        self.pitch, self.max_len = pitch, max_len

    def __call__(self, src, tracks_dir=None, segments=None, tracks=None, name=None) -> Transcript:
        t_start = time.time()
        name = name or (Path(src).stem if isinstance(src, (str, Path)) else "input")
        x = load_audio(src) if isinstance(src, (str, Path)) else np.asarray(src, dtype=np.float32)
        # 1 对齐与分段
        if segments is None:
            if tracks_dir is not None:
                segments, tracks = load_v4_outputs(tracks_dir, name)
                src_info = f"读取 {self.method} 输出"
            else:
                from ..pipeline import Pipeline
                self.log(f"[transcribe] 1/6 说话人分离（{self.method}）")
                r = Pipeline(method=self.method, model_dir=self.model_dir, log=self.log, **self.sep_params)(x, 16000)
                segments, tracks = r.segments, r.tracks
                src_info = f"现场运行 {self.method}"
        else:
            src_info = "调用方提供"
        utts = _timeline.build(segments, tracks, max_len=self.max_len)
        self.log(f"[transcribe] 1/6 时间线：{len(utts)} 句，{len(tracks)} 个说话人（{src_info}）")
        # 2 转写  3 标签
        self.log("[transcribe] 2/6 逐句转写（Paraformer + SenseVoice）")
        clips = {}
        make_inputs = _Inputs(x, tracks, self.modes, self.model_dir, self.enhance_partner_only, self.enhancers)
        for u in utts:
            cands = make_inputs(u)
            results = {k: self.asr(y, max(0.0, u.start - 0.12)) for k, y in cands.items()}
            pick = _pick_input(results)
            clips[u.id] = cands[pick]
            u.asr = results[pick]
            u.asr["input"] = pick
            if len(results) > 1:
                u.asr["input_candidates"] = {k: {"agreement": r.get("agreement"), "units": len(r.get("units", [])),
                                                 "uncertain": len(r.get("uncertain", []))} for k, r in results.items()}
        self.log("[transcribe] 3/6 情绪 / 韵律 / 事件")
        for u in utts:
            if u.asr.get("empty"):
                continue
            a, b = int(u.start * 16000), int(u.end * 16000)
            u.labels["prosody"] = _labels.prosody(tracks[u.speaker][a:b], u.start, len(u.asr["units"]),
                                                  u.asr.get("unit_times"), pitch=self.pitch)
            _labels.emotion_and_events(u, self.e2v, clips[u.id])
        _labels.describe(utts, _labels.speaker_stats(utts))
        # 4 场景
        self.log("[transcribe] 4/6 场景与角色")
        scenes = self.scene(x) if self.scene is not None else []
        from .scene import speaker_roles
        roles = speaker_roles(utts)
        # 5 组稿
        self.log(f"[transcribe] 5/6 组稿（{self.composer}）")
        audio_for = None
        if self.composer == "cloud-omni":       # 云端：每句都附音频
            def audio_for(part):
                return [(u.id, clips[u.id]) for u in part]
        elif self.composer == "omni":
            def audio_for(part):
                key = [u for u in part if u.labels.get("descriptors") or u.asr.get("uncertain")][:6]
                return [(u.id, clips[u.id]) for u in key]
        info = _compose.compose(utts, roles, scenes, self.llm, audio_for=audio_for, log=self.log)
        punct = self.asr.punct_source
        md = _compose.render(name, utts, roles, scenes, info, asr_info=f"，标点：{punct}")
        # 6 校验
        check = verify(md, utts)
        self.log(f"[transcribe] 6/6 原话校验：{'通过' if check['ok'] else '失败'}，{check['utterances']} 句，"
                 f"{check['checked_words']} 字/词，不确定 {check['uncertain_marks']} 处")
        n = [u for u in utts if not u.asr.get("empty")]
        meta = {"separation": f"{self.method}（{src_info}）", "punct": punct, "asr_input": self.asr_input, "composer": info["composer"],
                "emotion": self.e2v.name if self.e2v else "sensevoice", "seconds": round(time.time() - t_start, 1),
                "mean_agreement": round(float(np.mean([u.asr["agreement"] for u in n])), 3) if n else None}
        return Transcript(name, utts, roles, scenes, info, md, check, meta)
