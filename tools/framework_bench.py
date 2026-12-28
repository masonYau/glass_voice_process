"""实验：多套“录音 → 文字稿”框架在同一份清单上对比（全部使用国产模型）。

框架
  F2  千问专用识别分块：qwen-audio-3.1-asr-flash（保留方言、词级时间戳）+ v3 分段给说话人
  F3  豆包分块：按静音切成约 35 s 的块再听，时间锚定在原录音上
  F4  多路候选 + 文本大模型融合：豆包（原声 / 调音）+ 千问（原声 / 调音）→ DeepSeek 合并，并区分现场与背景
  F5  多路候选 + 听音裁决：同样的候选，加上原声和调音两路音频，由豆包边听边定稿
  F2n 对照：千问分块但不提供分段说话人以外的任何处理，只用原声
整段输入的基准（F0 / F1）由别的脚本产生，格式相同即可一起评分。

清单 manifest.json（不进仓库，含本机路径）：
  {"07": {"raw": "...wav", "v3": "..._balanced.wav", "segments": "..._segments.csv"}, ...}

用法
  python tools/framework_bench.py manifest.json 输出目录 --allow-cloud [--only F2,F3] [--rec 07]
Key：环境变量 DASHSCOPE_API_KEY、ARK_API_KEY（或 --ark-key-file）。单次模型调用的结果会缓存在 输出目录/cache。
"""
from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import io
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

SR = 16000
DASH = "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions"
DASH_ASR = "https://dashscope.aliyuncs.com/api/v1/services/aigc/multimodal-generation/generation"
ARK = "https://ark.cn-beijing.volces.com/api/v3/chat/completions"

LISTEN = """这是智能眼镜录下的一小段录音，时长 {dur:.1f} 秒，时间从 0 开始。戴眼镜的人叫"佩戴者"，离麦克风最近、声音最大；
跟他当面说话的人叫"对话者1"（更多人用"对话者2"），离得远、声音小；电视、短视频、广播里的声音叫"背景声"。
现场可能夹杂粤语。

请认真听，逐字写出每一句：
1. 按说话人轮换和停顿切句，给出开始、结束时间（秒，一位小数），不能超过 {dur:.1f}；
2. 标出说话人：佩戴者 / 对话者1 / 对话者2 / 背景声；
3. 逐字写，保留语气词、重复和口误，不润色；粤语按粤语原字写；声音小的句子也要写；
4. 听不清写"（听不清）"，不要猜，不要编造；两人同时说话分成两句，时间可以重叠。

只输出 JSON：{{"utterances": [{{"start": 0.0, "end": 3.2, "speaker": "佩戴者", "text": "……"}}]}}"""

FUSE = """下面是同一小段智能眼镜录音（时长 {dur:.1f} 秒）的几份机器转写，每份都有错漏。请合并成一份最可信的逐字稿。

说话人：戴眼镜的人是"佩戴者"，声音最大；当面说话的人是"对话者1"（更多人用"对话者2"），声音小；电视、短视频里的声音是"背景声"。
【声音分段】由程序按音量和声纹得出，时间准确；wearer 是佩戴者，partner_1 是对话者1，但背景声也可能被算进 partner。
{segs}

【候选转写】时间单位为秒；"千问"的候选每句时间准确，"豆包"的时间可能差 1 到 2 秒。
{cands}

合并规则：
1. 只能使用候选里出现过的内容，不许自己补写。多份一致的优先；不一致时按上下文选最通顺、最像口语原话的，不要把几种写法都留下；
2. 否定词、数字、姓名要特别小心：各份不一致又无法判断时，写"（存疑：甲／乙）"；
3. 只有一份候选有、又明显不合上下文的句子，很可能是编造的，删掉；合乎上下文的保留；
4. 粤语保留粤语原字；保留语气词、重复和口误，不润色；
5. 跟现场话题无关、像剧情对白的句子标"背景声"，不要混进现场对话；
6. 时间以声音分段和千问候选为准。
{extra}
只输出 JSON：{{"utterances": [{{"start": 0.0, "end": 3.2, "speaker": "佩戴者", "text": "……"}}]}}"""

EXTRA_AUDIO = """7. 前面附了两段音频：第一段是原声，第二段是调过音量的同一段。请边听边核对每个候选，以你听到的为准；候选都不对而你听得清楚时可以改正。
"""


class Client:
    def __init__(self, cache: Path, dash_key: str, ark_key: str):
        self.cache, self.dash, self.ark = cache, dash_key, ark_key
        cache.mkdir(parents=True, exist_ok=True)

    def post(self, url, body, timeout=240):
        payload = json.dumps(body, ensure_ascii=False).encode()
        f = self.cache / (hashlib.sha256(url.encode() + payload).hexdigest()[:24] + ".json")
        if f.exists():
            return json.loads(f.read_text(encoding="utf-8"))
        key = self.ark if "volces" in url else self.dash
        last = None
        for k in range(4):
            req = urllib.request.Request(url, payload, {"Content-Type": "application/json", "Authorization": "Bearer " + key})
            t = time.time()
            try:
                with urllib.request.urlopen(req, timeout=timeout) as r:
                    res = json.loads(r.read())
                res["_elapsed"] = round(time.time() - t, 1)
                f.write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
                return res
            except urllib.error.HTTPError as e:
                last = RuntimeError(f"HTTP {e.code} {e.read().decode('utf-8', 'replace')[:300]}")
                if e.code in (400, 401, 403, 404):
                    break
            except Exception as e:  # noqa: BLE001
                last = e
            time.sleep(4 * (k + 1))
        raise last


def mp3(y):
    import soundfile as sf
    b = io.BytesIO()
    sf.write(b, y, SR, format="MP3")
    return base64.b64encode(b.getvalue()).decode()


def parse_utts(raw):
    """宽松解析：整体 JSON 坏掉时逐句抽取，避免一个引号错误丢掉整份结果。"""
    m = re.search(r"[\[{].*[\]}]", raw, re.S)
    if m:
        try:
            o = json.loads(m.group(0))
            o = o.get("utterances", []) if isinstance(o, dict) else o
            return [u for u in o if isinstance(u, dict)]
        except ValueError:
            pass
    pat = r'"start"\s*:\s*([\d.]+)\s*,\s*"end"\s*:\s*([\d.]+)\s*,\s*"speaker"\s*:\s*"([^"]*)"\s*,\s*"text"[^"]*"([^"]*)"'
    return [{"start": float(a), "end": float(b), "speaker": s, "text": t} for a, b, s, t in re.findall(pat, raw)]


def chat_text(res):
    return res["choices"][0]["message"].get("content") or ""


def ark_listen(cl, model, audios, prompt):
    content = [{"type": "input_audio", "input_audio": {"data": a, "format": "mp3"}} for a in audios]
    body = {"model": model, "max_tokens": 8000, "temperature": 0.1, "thinking": {"type": "disabled"},
            "messages": [{"role": "user", "content": content + [{"type": "text", "text": prompt}]}]}
    return parse_utts(chat_text(cl.post(ARK, body)))


def qwen_asr(cl, model, y):
    body = {"model": model, "input": {"messages": [{"role": "user", "content": [
        {"type": "input_audio", "input_audio": {"data": "data:audio/mpeg;base64," + mp3(y)}}]}]},
        "parameters": {"format": "mp3", "sample_rate": str(SR), "keep_dialect": True}}
    s = cl.post(DASH_ASR, body)["output"].get("sentence") or {}
    words = [{"s": w["begin_time"] / 1000, "e": w["end_time"] / 1000, "t": w["text"] + (w.get("punctuation") or "")}
             for w in s.get("words") or []]
    out, cur = [], []
    for i, w in enumerate(words):
        cur.append(w)
        nxt = words[i + 1] if i + 1 < len(words) else None
        if nxt is None or re.search(r"[。？！?!]$", w["t"]) or nxt["s"] - w["e"] > 0.8:
            out.append({"start": cur[0]["s"], "end": cur[-1]["e"], "speaker": "", "text": "".join(x["t"] for x in cur)})
            cur = []
    return out


def load_segments(path):
    rows = list(csv.DictReader(open(path, encoding="utf-8-sig")))
    return [(float(r["start_s"]), float(r["end_s"]), r["speaker"]) for r in rows]


def cut(segs, dur, max_sec=35.0):
    """在分段之间最长的静音处切块。"""
    out, s = [], 0.0
    while dur - s > max_sec:
        lo, hi, prev, gaps = s + max_sec * 0.55, s + max_sec, 0.0, []
        for a, b, _ in segs:
            mid = (a + prev) / 2
            if a > prev and lo <= mid <= hi:
                gaps.append((a - prev, mid))
            prev = max(prev, b)
        c = max(gaps)[1] if gaps else hi
        out.append((s, c))
        s = c
    return out + [(s, dur)]


def speaker_by_segments(u, segs):
    score = {}
    for a, b, sp in segs:
        o = min(b, u["end"]) - max(a, u["start"])
        if o > 0:
            score[sp] = score.get(sp, 0) + o
    if not score:
        return u.get("speaker") or "对话者1"
    sp = max(score, key=score.get)
    return "佩戴者" if sp == "wearer" else sp.replace("partner_", "对话者")


def fmt_utts(us, speaker=True):
    return "\n".join(f"[{float(u.get('start') or 0):.1f}-{float(u.get('end') or 0):.1f}] "
                     + (f"{u.get('speaker')}：" if speaker and u.get("speaker") else "") + str(u.get("text", "")) for u in us) or "（没有识别到内容）"


def shift(us, off, dur):
    out = []
    for u in us:
        t = str(u.get("text") or "").strip()
        if not t:
            continue
        try:
            a, b = float(u.get("start") or 0), float(u.get("end") or 0)
        except (TypeError, ValueError):
            continue
        a = min(max(a, 0), dur)
        out.append({"start": round(off + a, 2), "end": round(off + min(max(b, a), dur), 2),
                    "speaker": str(u.get("speaker") or ""), "text": t})
    return out


def write(out: Path, fw, rec, title, us, meta):
    d = out / fw
    d.mkdir(parents=True, exist_ok=True)
    us = sorted(us, key=lambda u: u["start"])
    (d / f"input-{rec}.json").write_text(json.dumps({"framework": fw, "title": title, **meta, "utterances": us},
                                                    ensure_ascii=False, indent=1), encoding="utf-8")
    L = [f"# {fw} {title}：input-{rec}", ""]
    for u in us:
        m, s = divmod(u["start"], 60)
        L.append(f"`{int(m):02d}:{s:04.1f}` **{u['speaker']}**　{u['text']}  ")
    (d / f"input-{rec}.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"{fw} {rec}: {len(us)} 句 {sum(len(u['text']) for u in us)} 字")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("manifest")
    ap.add_argument("out")
    ap.add_argument("--only", default="F2n,F2,F3,F4,F5")
    ap.add_argument("--rec", default="")
    ap.add_argument("--ark-model", default="doubao-seed-2-1-lite-260915")
    ap.add_argument("--asr-model", default="qwen-audio-3.1-asr-flash")
    ap.add_argument("--fuse-model", default="deepseek-v4-pro")
    ap.add_argument("--ark-key-file")
    ap.add_argument("--chunk", type=float, default=35.0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--allow-cloud", action="store_true")
    ap.add_argument("--allow-real-upload", action="store_true")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from glass_voice_process.audio import load_audio
    from glass_voice_process.privacy import is_private, real_upload_allowed
    if not a.allow_cloud:
        sys.exit("会把录音上传到阿里云和火山引擎，请加 --allow-cloud 确认")
    man = json.loads(Path(a.manifest).read_text(encoding="utf-8"))
    recs = [r for r in man if not a.rec or r in a.rec.split(",")]
    for r in recs:
        if any(is_private(man[r][k]) for k in ("raw", "v3")) and not (a.allow_real_upload or real_upload_allowed()):
            sys.exit("拒绝：实采录音默认不得上传云端（确需上传请加 --allow-real-upload）")
    ark = open(a.ark_key_file, encoding="utf-8-sig").read().strip() if a.ark_key_file else os.environ.get("ARK_API_KEY", "")
    out = Path(a.out)
    cl = Client(out / "cache", os.environ.get("DASHSCOPE_API_KEY", ""), ark)
    want = set(a.only.split(","))

    jobs = []
    for r in recs:
        raw, v3, segs = load_audio(man[r]["raw"]), load_audio(man[r]["v3"]), load_segments(man[r]["segments"])
        dur = min(len(raw), len(v3)) / SR
        for i, (s, e) in enumerate(cut(segs, dur, a.chunk)):
            sl = slice(int(s * SR), int(e * SR))
            jobs.append({"rec": r, "i": i, "s": s, "dur": e - s, "raw": raw[sl], "v3": v3[sl],
                         "segs": [(max(x - s, 0), min(y - s, e - s), sp) for x, y, sp in segs if y > s and x < e]})
    print(f"{len(jobs)} 块")

    def guard(name, j, fn):
        t = time.time()
        try:
            return name, j, fn(), time.time() - t
        except Exception as ex:  # noqa: BLE001
            print(f"!! {name} {j['rec']}#{j['i']} 失败：{ex}")
            j.setdefault("failed", []).append(name)
            return name, j, [], time.time() - t

    need_dou, need_qw = want & {"F3", "F4", "F5"}, want & {"F2", "F2n", "F4", "F5"}
    tasks = []
    for j in jobs:
        for src in ("raw", "v3"):
            if need_qw:
                tasks.append((f"千问-{src}", j, lambda j=j, src=src: qwen_asr(cl, a.asr_model, j[src])))
            if need_dou:
                tasks.append((f"豆包-{src}", j, lambda j=j, src=src: ark_listen(
                    cl, a.ark_model, [mp3(j[src])], LISTEN.format(dur=j["dur"]))))
    t0 = time.time()
    with ThreadPoolExecutor(a.workers) as ex:
        for name, j, us, _ in ex.map(lambda t: guard(*t), tasks):
            j[name] = us
    print(f"候选识别 {time.time() - t0:.0f} s（{len(tasks)} 次调用，并行 {a.workers}）")

    def fuse(j, audio):
        cands = "\n\n".join(f"〔{n}{'原声' if s == 'raw' else '调音'}〕\n" + fmt_utts(j[f"{n}-{s}"], n == "豆包")
                            for n in ("豆包", "千问") for s in ("raw", "v3"))
        segs = "\n".join(f"{x:.1f}-{y:.1f} {sp}" for x, y, sp in j["segs"]) or "（没有检测到语音）"
        p = FUSE.format(dur=j["dur"], segs=segs, cands=cands, extra=EXTRA_AUDIO if audio else "")
        if audio:
            return ark_listen(cl, a.ark_model, [mp3(j["raw"]), mp3(j["v3"])], p)
        body = {"model": a.fuse_model, "temperature": 0.1, "enable_thinking": False, "max_tokens": 6000,
                "response_format": {"type": "json_object"}, "messages": [{"role": "user", "content": p}]}
        return parse_utts(chat_text(cl.post(DASH, body)))

    t1 = time.time()
    tasks = [(f, j, lambda j=j, f=f: fuse(j, f == "F5")) for j in jobs for f in ("F4", "F5") if f in want]
    with ThreadPoolExecutor(a.workers) as ex:
        for name, j, us, _ in ex.map(lambda t: guard(*t), tasks):
            j[name] = us
    if tasks:
        print(f"融合 / 裁决 {time.time() - t1:.0f} s（{len(tasks)} 次调用）")

    titles = {"F2n": ("千问专用识别分块（原声）", "千问-raw"), "F2": ("千问专用识别分块（调音）+ v3 说话人", "千问-v3"),
              "F3r": ("豆包分块（原声）", "豆包-raw"), "F3": ("豆包分块（调音）+ v3 说话人", "豆包-v3"),
              "F4": ("四路候选 + DeepSeek 文本融合", "F4"), "F5": ("四路候选 + 豆包听音裁决", "F5")}
    if "F3" in want:
        want.add("F3r")
    for fw, (title, src) in titles.items():
        if fw not in want:
            continue
        for r in recs:
            us = []
            for j in jobs:
                if j["rec"] != r:
                    continue
                for u in shift(j.get(src) or [], 0, j["dur"]):
                    if "背景" not in u["speaker"] and fw in ("F2", "F2n", "F3", "F3r"):
                        u["speaker"] = speaker_by_segments(u, j["segs"])
                    u["start"], u["end"] = round(u["start"] + j["s"], 2), round(u["end"] + j["s"], 2)
                    us.append(u)
            write(out, fw, r, title, us, {"models": {"asr": a.asr_model, "listen": a.ark_model, "fuse": a.fuse_model},
                                          "failed": [f"{j['i']}:{x}" for j in jobs if j["rec"] == r for x in j.get("failed", [])]})


if __name__ == "__main__":
    main()
