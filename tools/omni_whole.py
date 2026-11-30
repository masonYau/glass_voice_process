"""实验：把整段录音直接交给云端 Qwen-Omni，让它自己分句、判断说话人（佩戴者 / 对话者）、写出每句原话。

会上传整段音频到阿里云百炼，必须加 --allow-cloud；路径含"用户侧实采"的还要加 --allow-real-upload。
API Key 从环境变量 DASHSCOPE_API_KEY 读取。

用法
  python tools/omni_whole.py 录音.wav -o 输出目录 --allow-cloud [--allow-real-upload] [--model qwen3.8-omni-flash]
输出 {名}_omni_whole.json（逐句：开始/结束秒、说话人、文字）与 {名}_omni_whole.md。
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import os
import sys
import time
import urllib.request
from pathlib import Path

PROMPT = """这是用智能眼镜录下的一段对话录音（已做过音量平衡）。戴眼镜的人叫"佩戴者"，离麦克风很近；
其他人叫"对话者"，离得较远（如果有多个对话者，用"对话者1""对话者2"区分）。

请认真听完整段录音，完成：
1. 按说话人轮换和停顿把录音切成句子，给出每句的开始、结束时间（秒，保留一位小数）；
2. 判断每句是谁说的：佩戴者 / 对话者1 / 对话者2 ……；
3. 逐字写出每句说的话，保留语气词（嗯、呃、啊、那个、就是）、重复和口误，不要润色或改写；
   听不清的部分写成"（听不清）"，不要猜。
4. 两人同时说话时，分别作为两句输出，时间可以重叠。

只输出一个 JSON 对象，不要输出其他内容：
{"utterances": [{"start": 0.0, "end": 3.2, "speaker": "佩戴者", "text": "……"}, ...]}
"""


def _mp3_b64(y):
    import soundfile as sf
    buf = io.BytesIO()
    sf.write(buf, y, 16000, format="MP3")
    data = buf.getvalue()
    return "data:audio/mpeg;base64," + base64.b64encode(data).decode(), len(data)


def parse_utts(raw):
    """模型输出可能是 {"utterances": [...]}，也可能直接是 [...]（不带外层对象），两种都接受。"""
    starts = [i for i in (raw.find("{"), raw.find("[")) if i >= 0]
    if not starts:
        raise ValueError("输出里没有 JSON")
    obj, _ = json.JSONDecoder().raw_decode(raw[min(starts):])
    if isinstance(obj, list):
        return [u for u in obj if isinstance(u, dict)]
    if isinstance(obj, dict):
        if isinstance(obj.get("utterances"), list):
            return obj["utterances"]
        lists = [v for v in obj.values() if isinstance(v, list)]
        if lists:
            return lists[0]
        if "start" in obj:
            raise ValueError("只解析到单句，输出格式不对")
    raise ValueError("没有找到句子列表")


def keep_block(got, k, n_blocks, bs, cs, ce):
    out = []
    for u in got:
        try:
            st, en = float(u.get("start", 0)) + bs, float(u.get("end", 0)) + bs
        except (TypeError, ValueError):
            continue
        if cs <= st < ce or (k == n_blocks and st >= ce):
            out.append({**u, "start": round(st, 1), "end": round(en, 1), "block": k})
    return out


def write_outputs(out, name, model, source, blocks, utts, raws, chunk, overlap):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{name}_omni_whole.json").write_text(json.dumps(
        {"model": model, "source": str(source), "blocks": blocks, "chunk": chunk, "overlap": overlap,
         "utterances": utts, "raw": raws}, ensure_ascii=False, indent=1), encoding="utf-8")
    lines = [f"# 整段交给 {model}：{name}", "",
             f"> 分句、说话人、文字全部由云端模型给出，不是本地 ASR。按 {chunk:.0f} s 分块、重叠 {overlap:.0f} s 发送；"
             "各块的说话人编号由模型分别给出，跨块可能不一致。", ""]
    for u in utts:
        m, s2 = divmod(int(u["start"]), 60)
        lines.append(f"`{m:02d}:{s2:02d}` **{u.get('speaker', '?')}**：「{u.get('text', '')}」")
    (out / f"{name}_omni_whole.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out / f"{name}_omni_whole.md"


def reparse(path):
    """不重新上传：用已保存的原始输出重新解析一遍（修复解析问题后用）。"""
    p = Path(path)
    d = json.loads(p.read_text(encoding="utf-8"))
    blocks, utts = d["blocks"], []
    for k, ((bs, be, cs, ce), raw) in enumerate(zip(blocks, d["raw"]), 1):
        try:
            got = parse_utts(raw)
        except Exception as e:  # noqa: BLE001
            print(f"  块 {k} 解析失败：{e}")
            got = []
        kept = keep_block(got, k, len(blocks), bs, cs, ce)
        utts += kept
        print(f"  块 {k}：返回 {len(got)} 句，保留 {len(kept)} 句")
    utts.sort(key=lambda u: u["start"])
    name = p.name.replace("_omni_whole.json", "")
    return write_outputs(p.parent, name, d["model"], d.get("source", ""), blocks, utts, d["raw"],
                         d.get("chunk", 120), d.get("overlap", 10))


def _ask(a, key, y):
    data, nbytes = _mp3_b64(y)
    body = {"model": a.model, "stream": False, "modalities": ["text"], "temperature": 0.1,
            "reasoning_effort": "none", "response_format": {"type": "json_object"},
            "messages": [{"role": "user", "content": [
                {"type": "input_audio", "input_audio": {"data": data, "format": "mp3"}},
                {"type": "text", "text": PROMPT}]}]}
    req = urllib.request.Request(a.base_url.rstrip("/") + "/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json", "Authorization": f"Bearer {key}"})
    last = None
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=1800) as r:
                resp = json.loads(r.read())
            raw = resp["choices"][0]["message"]["content"]
            return parse_utts(raw), raw, resp.get("usage", {}), nbytes
        except Exception as e:  # noqa: BLE001
            last = e
            print(f"  第 {attempt + 1} 次失败：{e}")
    raise last


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("audio", help="录音；或配合 --reparse 给已有的 *_omni_whole.json")
    ap.add_argument("-o", "--out")
    ap.add_argument("--name", help="输出文件名前缀（默认取音频文件名）")
    ap.add_argument("--model", default="qwen3.8-omni-flash")
    ap.add_argument("--base-url", default="https://dashscope.aliyuncs.com/compatible-mode/v1")
    ap.add_argument("--chunk", type=float, default=120, help="分块长度（秒），0 = 整段一次发送")
    ap.add_argument("--overlap", type=float, default=10, help="相邻分块重叠（秒）")
    ap.add_argument("--allow-cloud", action="store_true")
    ap.add_argument("--allow-real-upload", action="store_true")
    ap.add_argument("--reparse", action="store_true", help="不上传，只用已保存的原始输出重新解析")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    if a.reparse:
        print(f"已写出 {reparse(a.audio)}")
        return
    if not a.allow_cloud:
        sys.exit("会把整段录音上传到阿里云，请加 --allow-cloud 确认")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from glass_voice_process.audio import load_audio
    from glass_voice_process.privacy import is_private
    if is_private(a.audio) and not a.allow_real_upload:
        sys.exit("拒绝：实采录音按项目规定不得上传云端（确需上传请加 --allow-real-upload）")
    key = os.environ.get("DASHSCOPE_API_KEY") or sys.exit("缺少环境变量 DASHSCOPE_API_KEY")
    x = load_audio(a.audio)
    dur = len(x) / 16000
    # 分块：每块 [s, e)，只保留开始时间落在本块"核心区"内的句子，重叠部分交给相邻块
    if a.chunk <= 0 or dur <= a.chunk + a.overlap:
        blocks = [(0.0, dur, 0.0, dur)]
    else:
        blocks, s = [], 0.0
        while s < dur:
            core_end = min(dur, s + a.chunk)
            blocks.append((max(0.0, s - a.overlap), min(dur, core_end + a.overlap), s, core_end))
            s = core_end
    t0 = time.time()
    utts, raws, usage = [], [], {"prompt_tokens": 0, "completion_tokens": 0}
    for k, (bs, be, cs, ce) in enumerate(blocks, 1):
        t = time.time()
        got, raw, us, nbytes = _ask(a, key, x[int(bs * 16000):int(be * 16000)])
        kb = keep_block(got, k, len(blocks), bs, cs, ce)
        utts += kb
        kept = len(kb)
        raws.append(raw)
        for f in usage:
            usage[f] += us.get(f, 0)
        print(f"  块 {k}/{len(blocks)} [{bs:.0f}-{be:.0f}s] MP3 {nbytes / 1e6:.2f} MB，{time.time() - t:.0f} s，"
              f"返回 {len(got)} 句，保留 {kept} 句")
    utts.sort(key=lambda u: u["start"])
    print(f"音频 {dur:.0f} s，共 {len(utts)} 句，用时 {time.time() - t0:.0f} s，用量 {usage}")
    md = write_outputs(a.out, a.name or Path(a.audio).stem, a.model, a.audio, blocks, utts, raws, a.chunk, a.overlap)
    print(f"已写出 {md}")


if __name__ == "__main__":
    main()
