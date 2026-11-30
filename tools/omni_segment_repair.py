"""实验：分句和说话人用本地结果（v4 分段 + 本地 ASR），文字交给云端 Qwen-Omni 听整段录音修正。

做法：按 --chunk 秒把录音分块（相邻块重叠 --overlap 秒）。每块把这一段的平衡录音（MP3）和
落在这块里的句子列表（id、说话人、相对本块的起止时间、主识别 text、第二识别 alt）一起发给 Omni，
让它对照录音只改每句的文字；分句、说话人、时间都不变。

会上传录音和识别文字到阿里云百炼：必须 --allow-cloud；实采（含 GLASS_VOICE_PRIVATE_MARKERS 中的目录）
还要 --allow-real-upload。API Key 取环境变量 DASHSCOPE_API_KEY。

用法
  python tools/omni_segment_repair.py 结果_transcript.json 平衡录音.wav --allow-cloud [--allow-real-upload]
输出与 transcript.json 同目录：{名}_repaired_seg_omni.md / .json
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

PROMPT = """你是中文口语对话转写稿的校对员。前面是用智能眼镜录下的一段对话录音（已做音量平衡），
下面是程序对这段录音的分句结果（JSON），每句有：id、说话人、start / end（相对这段录音开头的秒数）、
text（主识别结果）、alt（第二个识别模型的结果）。"佩戴者"离麦克风近，识别较准；"对话者"离得远、声音小，识别错误较多。

任务：按时间对照录音，逐句听清楚，修正每句 text 中的识别错误。

要求：
1. 以录音为准：听到的和 text 不一样时按听到的改，text 和 alt 都可以参考；
2. 分句、说话人、时间都已经确定，不要合并、拆分句子，也不要把一句的内容挪到另一句；
3. 每句只写它那段时间里那个人说的话；听不清的地方保持 text 原样，不要猜；
4. 保留口语原貌：语气词（嗯、呃、啊、那个、就是）、重复、口误都保留，不要润色、不要调整语序；
5. 可以结合整段对话的上下文帮助判断。

只输出一个 JSON 对象，键是 id，值是该句修正后的文字，覆盖所有给出的 id（不需要修改的也原样给出）：
{"u001": "……", "u002": "……"}

分句结果：
"""


def _mp3_b64(y):
    import soundfile as sf
    buf = io.BytesIO()
    sf.write(buf, y, 16000, format="MP3")
    return "data:audio/mpeg;base64," + base64.b64encode(buf.getvalue()).decode(), len(buf.getvalue())


def _first_json(raw):
    obj, _ = json.JSONDecoder().raw_decode(raw[raw.index("{"):])
    if not isinstance(obj, dict):
        raise ValueError("不是 JSON 对象")
    return obj


def _spk(sp):
    return "佩戴者" if sp == "wearer" else sp.replace("partner_", "对话者")


def ask(model, base_url, key, y, items, timeout=1800):
    data, nb = _mp3_b64(y)
    body = {"model": model, "stream": False, "modalities": ["text"], "temperature": 0.1,
            "reasoning_effort": "none", "response_format": {"type": "json_object"},
            "messages": [{"role": "user", "content": [
                {"type": "input_audio", "input_audio": {"data": data, "format": "mp3"}},
                {"type": "text", "text": PROMPT + json.dumps(items, ensure_ascii=False, indent=1)}]}]}
    req = urllib.request.Request(base_url.rstrip("/") + "/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json", "Authorization": f"Bearer {key}"})
    last = None
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                resp = json.loads(r.read())
            raw = resp["choices"][0]["message"]["content"]
            return _first_json(raw), raw, nb
        except Exception as e:  # noqa: BLE001
            last = e
            print(f"  第 {attempt + 1} 次失败：{e}")
    raise last


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("transcript", help="*_transcript.json（v4 分段 + 本地 ASR）")
    ap.add_argument("audio", help="整段平衡录音（如 v4 的 *_balanced.wav）")
    ap.add_argument("--model", default="qwen3.8-omni-flash")
    ap.add_argument("--base-url", default="https://dashscope.aliyuncs.com/compatible-mode/v1")
    ap.add_argument("--chunk", type=float, default=120)
    ap.add_argument("--overlap", type=float, default=10)
    ap.add_argument("--allow-cloud", action="store_true")
    ap.add_argument("--allow-real-upload", action="store_true")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from glass_voice_process.audio import load_audio
    from glass_voice_process.privacy import is_private
    if not a.allow_cloud:
        sys.exit("会把录音和识别文字上传到阿里云，请加 --allow-cloud 确认")
    from glass_voice_process.privacy import real_upload_allowed
    if (is_private(a.audio) or is_private(a.transcript)) and not (a.allow_real_upload or real_upload_allowed()):
        sys.exit("拒绝：实采录音按项目规定不得上传云端（确需上传请加 --allow-real-upload）")
    key = os.environ.get("DASHSCOPE_API_KEY") or sys.exit("缺少环境变量 DASHSCOPE_API_KEY")
    p = Path(a.transcript)
    d = json.loads(p.read_text(encoding="utf-8"))
    live = [u for u in d["utterances"] if not u["asr"].get("empty")]
    x = load_audio(a.audio)
    dur = len(x) / 16000
    fixed, raws, t0, s = {}, [], time.time(), 0.0
    k = 0
    while s < dur:
        k += 1
        ce = min(dur, s + a.chunk)
        bs, be = max(0.0, s - a.overlap), min(dur, ce + a.overlap)
        part = [u for u in live if s <= u["start"] < ce]
        if part:
            be = max(be, min(dur, max(u["end"] for u in part) + 0.5))     # 句子跨块时把整句包含进来
            items = [{"id": u["id"], "speaker": _spk(u["speaker"]), "start": round(u["start"] - bs, 1),
                      "end": round(u["end"] - bs, 1), "text": u["asr"]["text"],
                      "alt": u["asr"].get("sensevoice_itn") or u["asr"].get("sensevoice", "")} for u in part]
            t = time.time()
            try:
                got, raw, nb = ask(a.model, a.base_url, key, x[int(bs * 16000):int(be * 16000)], items)
            except Exception as e:  # noqa: BLE001
                print(f"  块 {k} 失败（{e}），保持原样")
                got, raw, nb = {}, "", 0
            raws.append(raw)
            for u in part:
                v = got.get(u["id"])
                fixed[u["id"]] = v.strip() if isinstance(v, str) and v.strip() else u["asr"]["text"]
            print(f"  块 {k} [{bs:.0f}-{be:.0f}s] {len(part)} 句，MP3 {nb / 1e6:.2f} MB，{time.time() - t:.0f} s，"
                  f"返回 {len(got)} 句")
        s = ce
    changed = [u["id"] for u in live if fixed.get(u["id"], u["asr"]["text"]) != u["asr"]["text"]]
    name = d["name"]
    lines = [f"# 修改版（Omni 听整段录音修正分句内容）：{name}", "",
             f"> 分句、说话人来自 v4 + 本地 ASR；文字由云端 {a.model} 对照整段平衡录音修正，**字词可能来自大模型**。"
             "标 ✎ 的句子被修改过（下一行是识别原文）。", ""]
    for u in d["utterances"]:
        if u["asr"].get("empty"):
            continue
        m, s2 = divmod(int(u["start"]), 60)
        new = fixed.get(u["id"], u["asr"]["text"])
        mark = " ✎" if u["id"] in changed else ""
        lines.append(f"`{m:02d}:{s2:02d}` **{_spk(u['speaker'])}**：「{new}」{mark} <!-- {u['id']} -->")
        if mark:
            lines.append(f"> 识别原文：「{u['asr']['text']}」")
    out_md = p.with_name(f"{name}_repaired_seg_omni.md")
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    p.with_name(f"{name}_repaired_seg_omni.json").write_text(json.dumps(
        {"name": name, "model": a.model, "audio": str(a.audio), "repaired": fixed, "changed": changed, "raw": raws},
        ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"改动 {len(changed)} / {len(live)} 句，用时 {time.time() - t0:.0f} s")
    print(f"已写出 {out_md}")


if __name__ == "__main__":
    main()
