"""实验：本机 CPU 运行开源 Qwen3-ASR（qwen-asr 包，transformers 后端），整段识别一段录音，并与云端结果比较。

需要单独的环境（qwen-asr 依赖固定版本的 transformers）：
  conda create -n qwen3asr python=3.12
  pip install torch --index-url https://download.pytorch.org/whl/cpu
  pip install -U qwen-asr
模型从 ModelScope 下载（Qwen/Qwen3-ASR-0.6B、Qwen/Qwen3-ASR-1.7B、Qwen/Qwen3-ForcedAligner-0.6B）。

用法
  python tools/bench_qwen3asr_local.py 录音.wav --model 模型目录 -o 输出目录 --name 名称
         [--ref 云端_qwen3asr_whole.json] [--ref-speakers omni_map.json] [--aligner 对齐模型目录] [--dtype bfloat16]
输出 {名}.json：文字、用时、RTF、峰值内存；若给 --ref，计算字错率（以云端为参照）与对话者部分的召回。
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import threading
import time
from pathlib import Path

_UNIT = re.compile(r"[A-Za-z][A-Za-z']*|\d+(?:\.\d+)?|[^\sA-Za-z\d]")
PUNCT = set("，。？！、；：,.?!;:…—～~“”\"'‘’（）()《》【】")


def units(t):
    return [x.lower() for x in _UNIT.findall(t or "") if x not in PUNCT]


def lev_ops(ref, hyp):
    """编辑距离及替换 / 删除 / 插入数。"""
    n, m = len(ref), len(hyp)
    D = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        D[i][0] = i
    for j in range(m + 1):
        D[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            D[i][j] = min(D[i - 1][j] + 1, D[i][j - 1] + 1, D[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]))
    i, j, s, d, ins = n, m, 0, 0, 0
    while i > 0 or j > 0:
        if i > 0 and j > 0 and D[i][j] == D[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]):
            s += ref[i - 1] != hyp[j - 1]
            i, j = i - 1, j - 1
        elif i > 0 and D[i][j] == D[i - 1][j] + 1:
            d, i = d + 1, i - 1
        else:
            ins, j = ins + 1, j - 1
    return D[n][m], s, d, ins


class PeakRSS:
    def __init__(self):
        import psutil
        self.p, self.peak, self.run = psutil.Process(os.getpid()), 0, True
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        while self.run:
            self.peak = max(self.peak, self.p.memory_info().rss)
            time.sleep(0.2)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("audio")
    ap.add_argument("--model", required=True)
    ap.add_argument("--aligner")
    ap.add_argument("-o", "--out", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float32"])
    ap.add_argument("--threads", type=int, default=0, help="torch 线程数，0 = 默认")
    ap.add_argument("--max-new-tokens", type=int, default=4096)
    ap.add_argument("--ref", help="云端 *_qwen3asr_whole.json，作为字错率参照")
    ap.add_argument("--ref-speakers", help="*_omni_map.json（参照文字按说话人分好的版本），用于统计对话者部分的召回")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    import soundfile as sf
    import torch
    if a.threads:
        torch.set_num_threads(a.threads)
    from qwen_asr import Qwen3ASRModel
    mem = PeakRSS()
    dtype = getattr(torch, a.dtype)
    t = time.time()
    kw = dict(dtype=dtype, device_map="cpu", max_inference_batch_size=1, max_new_tokens=a.max_new_tokens)
    if a.aligner:
        kw.update(forced_aligner=a.aligner, forced_aligner_kwargs=dict(dtype=dtype, device_map="cpu"))
    model = Qwen3ASRModel.from_pretrained(a.model, **kw)
    t_load = time.time() - t
    y, sr = sf.read(a.audio, dtype="float32")
    if y.ndim > 1:
        y = y.mean(axis=1)
    dur = len(y) / sr
    t = time.time()
    res = model.transcribe(audio=(y, sr), language="Chinese", return_time_stamps=bool(a.aligner))
    t_asr = time.time() - t
    mem.run = False
    r = res[0]
    text = r.text
    out = {"model": a.model, "dtype": a.dtype, "threads": torch.get_num_threads(), "audio_sec": round(dur, 1),
           "load_sec": round(t_load, 1), "asr_sec": round(t_asr, 1), "rtf": round(t_asr / dur, 3),
           "peak_rss_gb": round(mem.peak / 1e9, 2), "language": getattr(r, "language", None),
           "chars": len(units(text)), "text": text}
    if a.aligner and getattr(r, "time_stamps", None):
        out["time_stamps"] = [{"text": s.text, "start": s.start_time, "end": s.end_time} for s in r.time_stamps]
    if a.ref:
        ref = units(json.loads(Path(a.ref).read_text(encoding="utf-8"))["text"])
        hyp = units(text)
        dist, s, d, ins = lev_ops(ref, hyp)
        out["cer_vs_cloud"] = {"ref_chars": len(ref), "edits": dist, "sub": s, "del": d, "ins": ins,
                               "cer": round(dist / max(1, len(ref)), 3)}
    if a.ref_speakers:
        from difflib import SequenceMatcher
        segs = json.loads(Path(a.ref_speakers).read_text(encoding="utf-8"))["segments"]
        lab, seq = [], []
        for g in segs:
            us = units(g["text"])
            seq += us
            lab += ["W" if g["speaker"].replace(" ", "") == "佩戴者" else "P"] * len(us)
        hyp = units(text)
        hit = [False] * len(seq)
        for blk in SequenceMatcher(None, seq, hyp, autojunk=False).get_matching_blocks():
            for k in range(blk.a, blk.a + blk.size):
                hit[k] = True
        for sp, name in (("W", "wearer"), ("P", "partner")):
            idx = [k for k, l in enumerate(lab) if l == sp]
            out[f"recall_{name}"] = {"ref_chars": len(idx), "matched": sum(hit[k] for k in idx),
                                     "recall": round(sum(hit[k] for k in idx) / max(1, len(idx)), 3)}
    od = Path(a.out)
    od.mkdir(parents=True, exist_ok=True)
    (od / f"{a.name}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    (od / f"{a.name}.md").write_text(f"# 本地 {Path(a.model).name}（CPU，{a.dtype}）：{a.name}\n\n{text}\n", encoding="utf-8")
    show = {k: v for k, v in out.items() if k not in ("text", "time_stamps")}
    print(json.dumps(show, ensure_ascii=False))


if __name__ == "__main__":
    main()
