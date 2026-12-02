"""实验：本地分段（时间 + 说话人 + 本地识别）为框架，把 Qwen3-ASR 整段文字放到每一段上，交给云端 Qwen-Omni 完成。

Omni 同时拿到：整段平衡录音、本地分段列表、Qwen3-ASR 整段文字。它对每一段给出：
- speaker：可以沿用本地判断，也可以改，或标出新的对话者（对话者2、对话者3……）；
- text：以 Qwen3-ASR 的文字为主、本地识别为辅，放到对应分段上，可以适当调整让上下文通顺。
注意：这一版的文字允许大模型调整，不再是逐字原话；程序会统计和 Qwen3 原文的差异。

用法
  python tools/omni_map_text.py 本地_transcript.json qwen3asr_whole.json 平衡录音.wav -o 输出目录 --name 名称 --allow-cloud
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
from difflib import SequenceMatcher
from pathlib import Path

PROMPT = """前面是用智能眼镜录下的一段完整对话录音（已做音量平衡，时间从 0 开始）。"佩戴者"是戴眼镜的人，离麦克风近、声音大；
"对话者"离得远、声音小。

我给你两份材料：
【分段框架】程序切好的每一段：id、start / end（秒）、speaker（程序判断的说话人，可能有错）、local_text（本地识别结果，错字较多，有的段为空）。
【参考文字】云端识别模型对整段录音的转写，文字最准确，但没有分段、时间和说话人。

任务：边听录音，把【参考文字】按顺序分配到【分段框架】的每一段上，输出每段最终的说话人和文字。
要求：
1. 文字以【参考文字】为主，local_text 和录音为辅；按时间顺序分配，不要遗漏【参考文字】中的内容；
2. 可以适当调整文字（改正明显的错字、补上漏掉的个别字），让上下文语义通顺；但不要编造录音里没有说的内容，保留口语原貌；
3. 说话人可以修改：如果听出某段其实是另一个人说的，就改正；如果听出了新的说话人，用"对话者2""对话者3"等标出；
4. 某段录音里确实没有人说话（只是噪声），text 留空；
5. 每个 id 都要输出，顺序不变。

只输出一个 JSON 对象：{{"segments": [{{"id": "u001", "speaker": "佩戴者", "text": "……"}}, ...]}}

【分段框架】
{frame}

【参考文字】
{ref}
"""


def _spk(sp):
    return "佩戴者" if sp == "wearer" else sp.replace("partner_", "对话者")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("transcript", help="本地 *_transcript.json（分段 + 本地识别）")
    ap.add_argument("qwen3_json", help="*_qwen3asr_whole.json")
    ap.add_argument("audio", help="整段平衡录音")
    ap.add_argument("-o", "--out", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--model", default="qwen3.8-omni-flash")
    ap.add_argument("--base-url", default="https://dashscope.aliyuncs.com/compatible-mode/v1")
    ap.add_argument("--allow-cloud", action="store_true")
    ap.add_argument("--allow-real-upload", action="store_true")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    import soundfile as sf

    from glass_voice_process.audio import load_audio
    from glass_voice_process.privacy import is_private, real_upload_allowed
    from glass_voice_process.transcribe.asr import units
    if not a.allow_cloud:
        sys.exit("会把录音和文字上传到阿里云，请加 --allow-cloud 确认")
    if is_private(a.audio) and not (a.allow_real_upload or real_upload_allowed()):
        sys.exit("拒绝：实采录音按项目规定不得上传云端（确需上传请加 --allow-real-upload）")
    key = os.environ.get("DASHSCOPE_API_KEY") or sys.exit("缺少环境变量 DASHSCOPE_API_KEY")
    d = json.loads(Path(a.transcript).read_text(encoding="utf-8"))
    segs = sorted(d["utterances"], key=lambda u: u["start"])
    ref = json.loads(Path(a.qwen3_json).read_text(encoding="utf-8"))["text"]
    frame = [{"id": u["id"], "start": round(u["start"], 1), "end": round(u["end"], 1), "speaker": _spk(u["speaker"]),
              "local_text": u["asr"].get("text", "")} for u in segs]
    y = load_audio(a.audio)
    buf = io.BytesIO()
    sf.write(buf, y, 16000, format="MP3")
    data = "data:audio/mpeg;base64," + base64.b64encode(buf.getvalue()).decode()
    body = {"model": a.model, "stream": False, "modalities": ["text"], "temperature": 0.1,
            "reasoning_effort": "none", "response_format": {"type": "json_object"},
            "messages": [{"role": "user", "content": [
                {"type": "input_audio", "input_audio": {"data": data, "format": "mp3"}},
                {"type": "text", "text": PROMPT.format(frame=json.dumps(frame, ensure_ascii=False, indent=1), ref=ref)}]}]}
    req = urllib.request.Request(a.base_url.rstrip("/") + "/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json", "Authorization": f"Bearer {key}"})
    t = time.time()
    got, raw = None, ""
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=1800) as r:
                resp = json.loads(r.read())
            raw = resp["choices"][0]["message"]["content"]
            i = min(k for k in (raw.find("{"), raw.find("[")) if k >= 0)
            obj, _ = json.JSONDecoder().raw_decode(raw[i:])
            lst = obj if isinstance(obj, list) else obj.get("segments") or next(
                (v for v in obj.values() if isinstance(v, list)), [])
            got = {str(s.get("id")): s for s in lst if isinstance(s, dict)}
            break
        except Exception as e:  # noqa: BLE001
            print(f"  第 {attempt + 1} 次失败：{e}")
    if got is None:
        sys.exit("Omni 调用失败")
    out = []
    for u in segs:
        g = got.get(u["id"], {})
        out.append({"id": u["id"], "start": u["start"], "end": u["end"], "speaker_local": _spk(u["speaker"]),
                    "speaker": g.get("speaker") or _spk(u["speaker"]), "text": (g.get("text") or "").strip(),
                    "local_text": u["asr"].get("text", ""), "missing": u["id"] not in got})
    allt = [c for s in out for c in units(s["text"])]
    refu = units(ref)
    sim = SequenceMatcher(None, allt, refu, autojunk=False).ratio()
    changed_spk = sum(s["speaker"].replace(" ", "") != s["speaker_local"] for s in out)
    od = Path(a.out)
    od.mkdir(parents=True, exist_ok=True)
    (od / f"{a.name}_omni_map.json").write_text(json.dumps(
        {"model": a.model, "segments": out, "ref_units": len(refu), "out_units": len(allt), "sim_to_ref": round(sim, 3),
         "raw": raw}, ensure_ascii=False, indent=1), encoding="utf-8")
    lines = [f"# 本地分段框架 + Qwen3-ASR 文字，由 Omni 整合：{a.name}", "",
             "> 时间来自本地分段；说话人和文字由 Omni 结合录音、Qwen3-ASR 整段文字、本地识别给出，文字可能经大模型调整。"
             " 标 ⇄ 的是 Omni 改过说话人的段（括号里是本地判断）。", ""]
    for s in out:
        m, sec = divmod(int(s["start"]), 60)
        flag = f" ⇄（本地：{s['speaker_local']}）" if s["speaker"].replace(" ", "") != s["speaker_local"] else ""
        lines.append(f"`{m:02d}:{sec:02d}` **{s['speaker']}**：「{s['text']}」{flag} <!-- {s['id']} -->")
    (od / f"{a.name}_omni_map.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    import collections
    print(f"用时 {time.time() - t:.0f} s；{len(out)} 段，缺 {sum(s['missing'] for s in out)} 段，空 {sum(not s['text'] for s in out)} 段；"
          f"改说话人 {changed_spk} 段；说话人 {dict(collections.Counter(s['speaker'] for s in out))}；"
          f"文字 {len(allt)} 字（Qwen3 原文 {len(refu)} 字），与原文重合度 {sim:.2f}")
    print(f"已写出 {od / f'{a.name}_omni_map.md'}")


if __name__ == "__main__":
    main()
