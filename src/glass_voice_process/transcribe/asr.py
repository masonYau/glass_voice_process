"""第 2 步：逐句转写。

每句用自己的干净分轨送 Paraformer-zh（主识别，给出原话和逐字时间戳），再用 SenseVoice 识别一遍做交叉校验；
两者不一致的地方标为"不确定"（uncertain），保留 SenseVoice 的听法供人工复核。

原话只来自这里：最终文本 = Paraformer 的字词 + 标点（标点模型，或从 SenseVoice-ITN 结果对齐过来）。
标点不是"字"，校验时两层都查：带标点全文一致，去掉标点后与 Paraformer 原始输出逐字一致。
"""
from __future__ import annotations

import re
from difflib import SequenceMatcher

import numpy as np

from ..audio import SR

PUNCT = set("，。？！、；：,.?!;:…—～~“”\"'‘’（）()《》【】")
_UNIT = re.compile(r"[A-Za-z][A-Za-z']*|\d+(?:\.\d+)?|[^\sA-Za-z\d]")


def units(text: str) -> list[str]:
    """切成比较单位：一个汉字 / 一个英文词 / 一串数字；去掉标点和空白，英文转小写。"""
    return [t.lower() for t in _UNIT.findall(text or "") if t not in PUNCT]


def join_units(us) -> str:
    out = ""
    for u in us:
        if out and re.match(r"[A-Za-z\d]", u) and re.search(r"[A-Za-z\d]$", out):
            out += " "
        out += u
    return out


def _clean_sv(text: str) -> str:
    return re.sub(r"<\|[^|]*\|>", "", text or "").strip()


def _tag(s: str) -> str:
    s = (s or "").strip()
    m = re.fullmatch(r"<\|(.*)\|>", s)
    return (m.group(1) if m else s).strip()


class ASR:
    def __init__(self, model_dir=None, num_threads: int = 4, punct: str = "auto", log=print):
        import sherpa_onnx as so

        from . import models
        self.log = log
        pd = models.path("paraformer_zh", model_dir)
        sd = models.path("sensevoice", model_dir)
        self.para = so.OfflineRecognizer.from_paraformer(paraformer=str(pd / "model.int8.onnx"),
                                                         tokens=str(pd / "tokens.txt"), num_threads=num_threads)
        self.sv = so.OfflineRecognizer.from_sense_voice(model=str(sd / "model.int8.onnx"), tokens=str(sd / "tokens.txt"),
                                                        num_threads=num_threads, use_itn=False, language="auto")
        self.sv_itn = None
        self.punct = None
        punct_dir = models.path("punct", model_dir, required=False) if punct in ("auto", "model") else None
        if punct_dir is not None:
            cfg = so.OfflinePunctuationConfig(model=so.OfflinePunctuationModelConfig(
                ct_transformer=str(punct_dir / "model.onnx"), num_threads=num_threads))
            self.punct = so.OfflinePunctuation(cfg)
            self.punct_source = "ct-transformer"
        elif punct == "model":
            models.path("punct", model_dir)      # 抛出缺模型提示
        else:
            self.sv_itn = so.OfflineRecognizer.from_sense_voice(model=str(sd / "model.int8.onnx"),
                                                                tokens=str(sd / "tokens.txt"), num_threads=num_threads,
                                                                use_itn=True, language="auto")
            self.punct_source = "sensevoice-itn 对齐"

    @staticmethod
    def _run(rec, y):
        st = rec.create_stream()
        st.accept_waveform(SR, y)
        rec.decode_stream(st)
        return st.result

    def _punctuate(self, para_units, y):
        if not para_units:
            return "", None
        if self.punct is not None:
            return self.punct.add_punctuation(join_units(para_units)), None
        r = self._run(self.sv_itn, y)
        itn = _clean_sv(r.text)
        # SenseVoice-ITN 的单位 + 其后的标点
        toks = [t for t in _UNIT.findall(itn)]
        sv_units, after = [], {}
        for t in toks:
            if t in PUNCT:
                if sv_units:
                    after[len(sv_units) - 1] = after.get(len(sv_units) - 1, "") + t
            else:
                sv_units.append(t.lower())
        sm = SequenceMatcher(None, para_units, sv_units, autojunk=False)
        p_after = {}
        for a, b, n in sm.get_matching_blocks():
            for k in range(n):
                if b + k in after:
                    p_after[a + k] = after[b + k]
        # 句末没对上时，用 SenseVoice 的句末标点
        last = len(para_units) - 1
        if last not in p_after and sv_units and (len(sv_units) - 1) in after:
            p_after[last] = after[len(sv_units) - 1]
        out = ""
        for i, u in enumerate(para_units):
            if out and re.match(r"[A-Za-z\d]", u) and re.search(r"[A-Za-z\d]$", out):
                out += " "
            out += u + p_after.get(i, "")
        return out, itn

    def __call__(self, y: np.ndarray, t0: float) -> dict:
        """y：本句音频（16 kHz）；t0：音频起点在原始录音中的时间（秒）。"""
        if len(y) < int(0.2 * SR):
            return {"text": "", "raw": "", "units": [], "empty": True}
        rp = self._run(self.para, y)
        rs = self._run(self.sv, y)
        para_units = units(rp.text)
        sv_text = _clean_sv(rs.text)
        sv_units = units(sv_text)
        text, sv_itn = self._punctuate(para_units, y)

        # 交叉校验：逐单位对齐，不一致的区间标为不确定
        sm = SequenceMatcher(None, para_units, sv_units, autojunk=False)
        spans = []
        for op, i1, i2, j1, j2 in sm.get_opcodes():
            if op == "equal":
                continue
            if i1 == i2:            # SenseVoice 多听出来的字：挂在前一个（或后一个）字上
                if not para_units:
                    continue
                if i1 > 0:
                    i1, j1 = i1 - 1, max(0, j1 - 1)
                else:
                    i2, j2 = 1, min(len(sv_units), j2 + 1)
            if spans and i1 <= spans[-1]["i2"] + 1:
                spans[-1]["i2"] = max(spans[-1]["i2"], i2)
                spans[-1]["j2"] = j2
            else:
                spans.append({"i1": i1, "i2": i2, "j1": j1, "j2": j2})
        uncertain = [{"unit_start": s["i1"], "unit_end": s["i2"],
                      "paraformer": join_units(para_units[s["i1"]:s["i2"]]),
                      "sensevoice": join_units(sv_units[s["j1"]:s["j2"]])} for s in spans]
        n_a, n_b = len(para_units), len(sv_units)
        agree = 1.0 if n_a + n_b == 0 else 2 * sum(b.size for b in sm.get_matching_blocks()) / (n_a + n_b)

        # Paraformer 逐 token 时间戳 → 逐单位（英文 BPE 的 "@@" 片段并入下一个）
        ts = list(getattr(rp, "timestamps", []) or [])
        tk = list(getattr(rp, "tokens", []) or [])
        unit_t = []
        if ts and len(ts) == len(tk):
            pend = None
            for tok, t in zip(tk, ts):
                if pend is None:
                    pend = t
                if tok.endswith("@@"):
                    continue
                unit_t.append(round(t0 + pend, 2))
                pend = None
        if len(unit_t) != len(para_units):
            unit_t = []
        lp = list(getattr(rp, "ys_log_probs", []) or [])
        conf = round(float(np.exp(np.mean(lp))), 3) if lp else None
        ts_source = "paraformer" if unit_t else None
        if not unit_t:       # 退而用 SenseVoice 的时间戳：对齐上的字直接取，没对上的在前后之间插值
            sts, stk = list(getattr(rs, "timestamps", []) or []), list(getattr(rs, "tokens", []) or [])
            sv_ut = []
            for tok, t in zip(stk, sts):
                sv_ut += [t0 + t] * len(units(_clean_sv(tok)))
            if len(sv_ut) == len(sv_units) and para_units:
                arr = np.full(len(para_units), np.nan)
                for a_, b_, n_ in sm.get_matching_blocks():
                    arr[a_:a_ + n_] = sv_ut[b_:b_ + n_]
                ok = ~np.isnan(arr)
                if ok.sum() >= max(2, len(arr) // 2):
                    idx = np.arange(len(arr))
                    arr = np.interp(idx, idx[ok], arr[ok])
                    unit_t = [round(float(v), 2) for v in np.maximum.accumulate(arr)]
                    ts_source = "sensevoice 对齐"
        return {
            "text": text,                       # 最终原话（Paraformer 字词 + 标点）
            "raw": rp.text.strip(),             # Paraformer 原始输出
            "units": para_units,
            "unit_times": unit_t,               # 每个字/词的起始时间（秒，绝对时间），可能为空
            "unit_times_source": ts_source,
            "confidence": conf,                 # Paraformer 平均 token 概率（模型给出时）
            "punct_source": self.punct_source,
            "sensevoice": sv_text,
            "sensevoice_itn": sv_itn,
            "agreement": round(agree, 3),       # 两个模型的一致率（0~1）
            "uncertain": uncertain,
            "lang": _tag(getattr(rs, "lang", "")),
            "sv_emotion": _tag(getattr(rs, "emotion", "")),
            "sv_event": _tag(getattr(rs, "event", "")),
            "empty": not para_units,
        }
