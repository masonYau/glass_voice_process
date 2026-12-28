"""实验：整段候选融合框架（接 framework_bench.py 的产物，输出格式相同）。

  F6  整段多路 + 文本融合：豆包整段（原声、调音）+ 千问整段与分块（调音）→ 开源权重的 DeepSeek 一次看完整段再合并
  F9  改进版：豆包整段（原声、调音）+ 豆包分块 + 千问分块 → DeepSeek 只定文字和现场 / 背景；
      时间由程序对齐到分块候选，说话人由程序按 v3 分段判定
  F7  纯本地、全开源、不用大模型：Qwen3-ASR-1.7B 分块文字，对齐到本地 Paraformer 的时间和 v3 说话人
  F8  全开源模型：Qwen3-ASR 1.7B / 0.6B + Paraformer + SenseVoice 四路 → DeepSeek（开源权重）合并

用法
  python tools/framework_fuse_whole.py sources.json 输出目录 --allow-cloud [--only F6,F7,F8]
sources.json（不进仓库）：
  {"07": {"dur": 299.7, "segments": "..csv", "local": ".._transcript.json",
          "F6": {"豆包整段原声": "F1.json", ...}, "F8": {"Qwen3-ASR-1.7B": "..chunk30.json", ...}}}
F7 不联网；F6 / F8 只把文字发给大模型，不上传音频。
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from difflib import SequenceMatcher
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from framework_bench import DASH, Client, chat_text, fmt_utts, load_segments, parse_utts, shift, speaker_by_segments, write  # noqa: E402

PROMPT = """下面是同一段智能眼镜录音（时长 {dur:.0f} 秒）的几份机器转写，每份都有错漏。请通读全部内容、弄清在聊什么，再合并成一份最可信的逐字稿。

说话人：戴眼镜的人是"佩戴者"，声音最大；当面说话的人是"对话者1"（更多人用"对话者2"），声音小；电视、短视频里的声音是"背景声"。
【声音分段】程序按音量和声纹得出，时间准确；wearer 是佩戴者，partner_1 一般是对话者1，但背景声也可能被算进 partner。
{segs}

【候选转写】
{cands}

{hint}

合并规则：
1. 只能使用候选里出现过的内容，不许自己补写。多份一致的优先；不一致时按整段上下文选最合理、最像口语原话的，同一句不要重复写；
2. 否定词、数字、金额、姓名各份不一致又无法判断时，写"（存疑：甲／乙）"；
3. 只有一份候选有、又明显不合上下文的句子，很可能是编造的，删掉；合乎上下文的保留；
4. 粤语保留粤语原字；保留语气词、重复和口误，不润色；
5. 与现场话题无关、像剧情对白的句子，说话人标"背景声"，也要写出来，不要混进现场对话；
6. 每句按说话人轮换切开，时间用原录音的秒数，以声音分段和标明时间准确的候选为准。

只输出 JSON：{{"utterances": [{{"start": 0.0, "end": 3.2, "speaker": "佩戴者", "text": "……"}}]}}"""

HINT = {"F9": "标着“时间不准”的候选听的是整段录音，上下文理解最好，文字优先参考它们；分块候选时间准确，声音小的句子可能只有它们听到。\n"
              "每一句都要单独成一条，不要把几句话并成一大段；同一句话只写一次，写完最后一句就结束，不要从头重复。",
        "F6": "候选里标着“时间不准”的，时间越往后偏得越多，只能参考文字和先后顺序。",
        "F8": "这几份都来自小模型，声音小的对话者错字很多，可以参考同音字判断原话，但拿不准时写“（听不清）”。"}
_P = re.compile(r"[^\w]+")


def load_any(path):
    """统一读取：本工具的 utterances、千问整段（词级时间戳）、本地分块文字。"""
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    if "output" in d:
        ws, out, cur = d["output"]["sentence"].get("words") or [], [], []
        for i, w in enumerate(ws):
            cur.append(w)
            if i + 1 == len(ws) or re.search(r"[。？！]", w.get("punctuation") or "") or ws[i + 1]["begin_time"] - w["end_time"] > 800:
                out.append({"start": cur[0]["begin_time"] / 1000, "end": cur[-1]["end_time"] / 1000, "speaker": "",
                            "text": "".join(x["text"] + (x.get("punctuation") or "") for x in cur)})
                cur = []
        return out
    if "texts" in d:
        return [{"start": a, "end": b, "speaker": "", "text": t} for (a, b), t in zip(d["bounds"], d["texts"])]
    if d.get("utterances"):
        return d["utterances"]
    return parse_utts(d.get("raw", ""))


def local_text(tr, key):
    out = []
    for u in tr["utterances"]:
        a = u["asr"]
        t = a.get("text") if key == "text" else (a.get("sensevoice") or a.get("check") or {})
        if isinstance(t, dict):
            t = t.get("text", "")
        if t:
            out.append({"start": u["start"], "end": u["end"], "speaker": u["speaker"], "text": t})
    return out


def framework7(src, segs):
    """分块文字按句切开，再用逐字对齐从 Paraformer 借时间；说话人按时间落在哪个 v3 分段决定。"""
    tr = json.loads(Path(src["local"]).read_text(encoding="utf-8"))
    ref = [(c, t) for u in tr["utterances"] for c, t in zip(u["asr"].get("units") or [], u["asr"].get("unit_times") or [])]
    out = []
    for b in load_any(src["F8"]["Qwen3-ASR-1.7B"]):
        sents = [s for s in re.split(r"(?<=[。？！?!])", b["text"]) if _P.sub("", s)]
        chars = [(c, i) for i, s in enumerate(sents) for c in _P.sub("", s)]
        rr = [(c, t) for c, t in ref if b["start"] - 0.5 <= t <= b["end"] + 0.5]
        times = [None] * len(chars)
        for x, y, n in SequenceMatcher(None, [c for c, _ in chars], [c for c, _ in rr], autojunk=False).get_matching_blocks():
            for k in range(n):
                times[x + k] = rr[y + k][1]
        known = [(-1, b["start"])] + [(i, t) for i, t in enumerate(times) if t is not None] + [(len(chars), b["end"])]
        for (i0, t0), (i1, t1) in zip(known, known[1:]):
            for i in range(max(i0 + 1, 0), i1):
                times[i] = t0 + (t1 - t0) * (i - i0) / (i1 - i0)
        for i, s in enumerate(sents):
            ts = [t for t, (_, k) in zip(times, chars) if k == i]
            u = {"start": round(min(ts), 2), "end": round(max(ts) + 0.2, 2), "speaker": "", "text": s.strip()}
            u["speaker"] = speaker_by_segments(u, segs)
            out.append(u)
    return out


def anchor(us, refs, segs, dur):
    """把融合后的文字逐字对齐到时间准确的候选，重算每句起止；非背景句的说话人按 v3 分段判定。"""
    chars = [(c, i) for i, u in enumerate(us) for c in _P.sub("", u["text"])]
    T = [None] * len(chars)
    for ref in refs:
        rr = []
        for u in sorted(ref, key=lambda u: u["start"]):
            t = _P.sub("", u["text"])
            rr += [(c, u["start"] + (u["end"] - u["start"]) * k / max(len(t), 1)) for k, c in enumerate(t)]
        for x, y, n in SequenceMatcher(None, [c for c, _ in chars], [c for c, _ in rr], autojunk=False).get_matching_blocks():
            if n >= 3:
                for k in range(n):
                    if T[x + k] is None:
                        T[x + k] = rr[y + k][1]
    hi, keep = 0.0, []                       # 去掉破坏先后顺序的离群对齐点
    vals = [t for t in T if t is not None]
    for i, t in enumerate(T):
        if t is None:
            continue
        later = [v for v in T[i + 1:i + 40] if v is not None]
        if t + 2 >= hi and (not later or t <= sorted(later)[len(later) // 2] + 2):
            keep.append((i, t))
            hi = max(hi, t)
    if not vals:
        return us
    known = [(-1, 0.0)] + keep + [(len(chars), dur)]
    full = dict(keep)
    for (i0, t0), (i1, t1) in zip(known, known[1:]):
        for i in range(i0 + 1, i1):          # 缺口按正常语速从最近的锚点推，不均摊到长静音里
            full[i] = min(t0 + 0.2 * (i - i0), t1) if i - i0 <= i1 - i or i1 == len(chars) else max(t1 - 0.2 * (i1 - i), t0)
    out = []
    for i, u in enumerate(us):
        ts = [full[k] for k, (_, j) in enumerate(chars) if j == i]
        if not ts:
            continue
        v = {**u, "start": round(min(ts), 2), "end": round(min(max(ts) + 0.2, dur), 2), "start_llm": u["start"]}
        if "背景" not in v["speaker"]:
            v["speaker"] = speaker_by_segments(v, segs)
        out.append(v)
    return out


LABEL = """下面是智能眼镜录音的逐字稿，每行是：编号、秒数、说话人、内容。现场是戴眼镜的人和身边的人在当面聊天；
同时可能有电视、短视频的对白混进来（人物和话题跟现场聊天无关）。
请通读全文，先弄清现场在聊什么，再找出所有属于电视 / 短视频对白的行。拿不准的当作现场。没有就给空列表。

{lines}

只输出 JSON：{{"background": [编号, ...]}}"""


def dedupe(us):
    """去掉与相邻句几乎同一时刻、且内容被相邻句包含的碎句（多路候选各写一遍造成）。"""
    out = []
    for i, u in enumerate(us):
        t = _P.sub("", u["text"])
        near = [v for v in us[max(0, i - 2):i + 3] if v is not u and abs(v["start"] - u["start"]) < 1.6]
        if any(t in _P.sub("", v["text"]) and (len(t) < len(_P.sub("", v["text"])) or us.index(v) < i) for v in near):
            continue
        out.append(u)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sources")
    ap.add_argument("out")
    ap.add_argument("--only", default="F6,F7,F8")
    ap.add_argument("--fuse-model", default="deepseek-v4-pro")
    ap.add_argument("--allow-cloud", action="store_true")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    want = a.only.split(",")
    if set(want) & {"F6", "F8", "F9"} and not a.allow_cloud:
        sys.exit("F6 / F8 会把转写文字发给云端大模型，请加 --allow-cloud 确认")
    S = json.loads(Path(a.sources).read_text(encoding="utf-8"))
    out = Path(a.out)
    cl = Client(out / "cache", os.environ.get("DASHSCOPE_API_KEY", ""), "")

    def one(job):
        rec, fw = job
        src, segs = S[rec], load_segments(S[rec]["segments"])
        if fw == "F7":
            return rec, fw, framework7(src, segs), 0
        cands = {n: load_any(p) for n, p in src[fw].items()}
        if fw == "F8":
            tr = json.loads(Path(src["local"]).read_text(encoding="utf-8"))
            cands["Paraformer（逐段，时间准确）"] = local_text(tr, "text")
            sv = local_text(tr, "sv")
            if sv:
                cands["SenseVoice（逐段，时间准确）"] = sv
        p = PROMPT.format(dur=src["dur"], hint=HINT[fw], segs="\n".join(f"{x:.1f}-{y:.1f} {sp}" for x, y, sp in segs),
                          cands="\n\n".join(f"〔{n}〕\n" + fmt_utts(us) for n, us in cands.items()))
        body = {"model": a.fuse_model, "temperature": 0.1, "enable_thinking": False, "max_tokens": 12000,
                "response_format": {"type": "json_object"}, "messages": [{"role": "user", "content": p}]}
        r = cl.post(DASH, body, timeout=500)
        us, el = shift(parse_utts(chat_text(r)), 0, src["dur"]), r.get("_elapsed") or 0
        if fw != "F9":
            return rec, fw, us, el
        exact = [v for n, v in cands.items() if "时间准确" in n]
        for _ in range(3):                    # 大模型有时提前收尾：分块候选后面还有内容就让它接着写
            us = anchor(us, exact, segs, src["dur"])
            last = max((u["end"] for u in us), default=0)
            rest = [u for v in exact for u in v if u["start"] > last + 1 and len(_P.sub("", u["text"])) >= 4]
            if len(rest) < 2:
                break
            body["messages"] = body["messages"][:1] + [
                {"role": "assistant", "content": json.dumps({"utterances": [{k: u[k] for k in ("start", "end", "speaker", "text")} for u in us]}, ensure_ascii=False)},
                {"role": "user", "content": f"还没写完，{last:.0f} 秒以后候选里仍有内容。请从最后一句之后接着写，只输出新增的句子，JSON 格式不变。"}]
            r = cl.post(DASH, body, timeout=500)
            el += r.get("_elapsed") or 0
            new = shift(parse_utts(chat_text(r)), 0, src["dur"])
            if not new:
                break
            us = us + new
        us = dedupe(anchor(us, exact, segs, src["dur"]))
        lines = "\n".join(f"{i} [{u['start']:.0f}] {'佩戴者' if u['speaker'] == '佩戴者' else '其他'}：{u['text']}" for i, u in enumerate(us))
        r = cl.post(DASH, {**body, "max_tokens": 2000, "messages": [{"role": "user", "content": LABEL.format(lines=lines)}]})
        el += r.get("_elapsed") or 0
        bg = set(json.loads(re.search(r"\{.*\}", chat_text(r), re.S).group(0)).get("background") or [])
        for i, u in enumerate(us):
            u["speaker"] = "背景声" if i in bg else speaker_by_segments({**u, "speaker": ""}, segs)
        return rec, fw, us, round(el, 1)

    titles = {"F9": "整段定文字 + 分块定时间 + 程序定说话人（改进版）", "F6": "整段多路 + DeepSeek 融合", "F7": "纯本地开源（Qwen3-ASR-1.7B + Paraformer 时间）", "F8": "开源四路 + DeepSeek 融合"}
    t = time.time()
    with ThreadPoolExecutor(6) as ex:
        for rec, fw, us, el in ex.map(one, [(r, f) for r in S for f in want]):
            write(out, fw, rec, titles[fw], us, {"models": {"fuse": a.fuse_model}, "elapsed_s": el})
            print(f"   {fw} {rec} 融合用时 {el} s")
    print(f"共 {time.time() - t:.0f} s")


if __name__ == "__main__":
    main()
