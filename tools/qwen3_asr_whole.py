"""实验：整段录音直接交给云端 Qwen3-ASR，不传本地分句和识别结果。

Qwen3-ASR（qwen3-asr-flash）一次最多 5 分钟、Base64 后 ≤10 MB，返回一整段带标点的文字，没有时间戳和说话人；
这里按句末标点切成句子。必须 --allow-cloud；实采还要 --allow-real-upload。Key 取 DASHSCOPE_API_KEY。

用法
  python tools/qwen3_asr_whole.py 录音.wav -o 输出目录 --name 名称 --allow-cloud [--allow-real-upload]
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import os
import re
import sys
import time
import urllib.request
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("audio")
    ap.add_argument("-o", "--out", required=True)
    ap.add_argument("--name")
    ap.add_argument("--model", default="qwen3-asr-flash")
    ap.add_argument("--base-url", default="https://dashscope.aliyuncs.com/compatible-mode/v1")
    ap.add_argument("--allow-cloud", action="store_true")
    ap.add_argument("--allow-real-upload", action="store_true")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    import soundfile as sf

    from glass_voice_process.audio import load_audio
    from glass_voice_process.privacy import is_private
    if not a.allow_cloud:
        sys.exit("会把整段录音上传到阿里云，请加 --allow-cloud 确认")
    from glass_voice_process.privacy import real_upload_allowed
    if is_private(a.audio) and not (a.allow_real_upload or real_upload_allowed()):
        sys.exit("拒绝：实采录音按项目规定不得上传云端（确需上传请加 --allow-real-upload）")
    key = os.environ.get("DASHSCOPE_API_KEY") or sys.exit("缺少环境变量 DASHSCOPE_API_KEY")
    y = load_audio(a.audio)
    if len(y) > 300 * 16000:
        sys.exit("qwen3-asr-flash 一次最多 5 分钟")
    buf = io.BytesIO()
    sf.write(buf, y, 16000, format="MP3")
    data = "data:audio/mpeg;base64," + base64.b64encode(buf.getvalue()).decode()
    body = {"model": a.model, "stream": False, "asr_options": {"enable_itn": False, "language": "zh"},
            "messages": [{"role": "user", "content": [{"type": "input_audio", "input_audio": {"data": data}}]}]}
    req = urllib.request.Request(a.base_url.rstrip("/") + "/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json", "Authorization": f"Bearer {key}"})
    t = time.time()
    try:
        with urllib.request.urlopen(req, timeout=900) as r:
            resp = json.loads(r.read())
    except urllib.error.HTTPError as e:
        sys.exit(f"HTTP {e.code}：{e.read().decode('utf-8', 'replace')[:500]}")
    msg = resp["choices"][0]["message"]
    text = (msg.get("content") or "").strip()
    sents = [s for s in re.split(r"(?<=[。！？!?])", text) if s.strip()]
    name = a.name or Path(a.audio).stem
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{name}_qwen3asr_whole.json").write_text(json.dumps(
        {"model": a.model, "source": str(a.audio), "text": text, "sentences": sents,
         "annotations": msg.get("annotations"), "usage": resp.get("usage")}, ensure_ascii=False, indent=1), encoding="utf-8")
    (out / f"{name}_qwen3asr_whole.md").write_text(
        f"# Qwen3-ASR 整段识别：{name}\n\n> 没有时间戳和说话人，按句末标点分句。\n\n" + "\n".join(f"- {s}" for s in sents) + "\n",
        encoding="utf-8")
    print(f"MP3 {len(buf.getvalue()) / 1e6:.1f} MB，用时 {time.time() - t:.0f} s，{len(text)} 字符，{len(sents)} 句，用量 {resp.get('usage')}")
    print(f"已写出 {out / f'{name}_qwen3asr_whole.md'}")


if __name__ == "__main__":
    main()
