"""实验：分句和说话人用本地结果（v4 分段 + 本地 ASR），每句的录音片段交给云端 Qwen3-ASR 重新识别。

Qwen3-ASR 不给时间戳，所以按句调用；可以用 system 消息传上下文（本地两个识别结果 + 前两句的文字），
帮助它在嘈杂环境里认出词。--no-context 时不给上下文，用来对比上下文是帮忙还是让它照抄。

会上传录音片段和识别文字到阿里云百炼：必须 --allow-cloud；实采还要 --allow-real-upload。Key 取 DASHSCOPE_API_KEY。

用法
  python tools/qwen3_asr_repair.py 结果_transcript.json 平衡录音.wav --allow-cloud [--allow-real-upload] [--no-context]
输出与 transcript.json 同目录：{名}_qwen3asr[_noctx].md / .json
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
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def _wav_b64(y):
    import numpy as np
    import soundfile as sf
    buf = io.BytesIO()
    sf.write(buf, np.clip(y, -1, 1).astype("float32"), 16000, format="WAV", subtype="PCM_16")
    return "data:audio/wav;base64," + base64.b64encode(buf.getvalue()).decode()


def _spk(sp):
    return "佩戴者" if sp == "wearer" else sp.replace("partner_", "对话者")


def asr(model, base_url, key, y, context=None, timeout=300):
    msgs = []
    if context:
        msgs.append({"role": "system", "content": [{"type": "text", "text": context}]})
    msgs.append({"role": "user", "content": [{"type": "input_audio", "input_audio": {"data": _wav_b64(y)}}]})
    body = {"model": model, "messages": msgs, "stream": False, "asr_options": {"enable_itn": False, "language": "zh"}}
    req = urllib.request.Request(base_url.rstrip("/") + "/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json", "Authorization": f"Bearer {key}"})
    last = None
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                resp = json.loads(r.read())
            msg = resp["choices"][0]["message"]
            info = (msg.get("annotations") or [{}])[0]
            return (msg.get("content") or "").strip(), info.get("emotion"), info.get("language")
        except Exception as e:  # noqa: BLE001
            last = e
            time.sleep(2 * (attempt + 1))
    raise last


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("transcript")
    ap.add_argument("audio", help="整段录音（如 v4 的 *_balanced.wav），按每句时间截取")
    ap.add_argument("--model", default="qwen3-asr-flash")
    ap.add_argument("--base-url", default="https://dashscope.aliyuncs.com/compatible-mode/v1")
    ap.add_argument("--no-context", action="store_true")
    ap.add_argument("--pad", type=float, default=0.2, help="每句前后多截的秒数")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--allow-cloud", action="store_true")
    ap.add_argument("--allow-real-upload", action="store_true")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from glass_voice_process.audio import load_audio
    from glass_voice_process.privacy import is_private
    if not a.allow_cloud:
        sys.exit("会把录音片段和识别文字上传到阿里云，请加 --allow-cloud 确认")
    from glass_voice_process.privacy import real_upload_allowed
    if (is_private(a.audio) or is_private(a.transcript)) and not (a.allow_real_upload or real_upload_allowed()):
        sys.exit("拒绝：实采录音按项目规定不得上传云端（确需上传请加 --allow-real-upload）")
    key = os.environ.get("DASHSCOPE_API_KEY") or sys.exit("缺少环境变量 DASHSCOPE_API_KEY")
    p = Path(a.transcript)
    d = json.loads(p.read_text(encoding="utf-8"))
    live = sorted([u for u in d["utterances"] if not u["asr"].get("empty")], key=lambda u: u["start"])
    x = load_audio(a.audio)

    def job(i):
        u = live[i]
        y = x[int(max(0, u["start"] - a.pad) * 16000):int((u["end"] + a.pad) * 16000)]
        ctx = None
        if not a.no_context:
            prev = "；".join(f"{_spk(v['speaker'])}：{v['asr']['text']}" for v in live[max(0, i - 2):i])
            ctx = (f"这是用智能眼镜录下的日常对话中的一句，说话人是{_spk(u['speaker'])}。"
                   + (f"前文：{prev}。" if prev else "")
                   + f"其他识别模型对这一句的结果（可能有错）：{u['asr']['text']}；{u['asr'].get('sensevoice', '')}")
        t = time.time()
        try:
            text, emo, lang = asr(a.model, a.base_url, key, y, ctx)
        except Exception as e:  # noqa: BLE001
            return u["id"], None, None, f"失败：{e}", time.time() - t
        return u["id"], text, emo, None, time.time() - t

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        res = list(ex.map(job, range(len(live))))
    out, emos, fails = {}, {}, []
    for uid, text, emo, err, _ in res:
        if err:
            fails.append((uid, err))
        out[uid] = text if text else next(u["asr"]["text"] for u in live if u["id"] == uid)
        emos[uid] = emo
    changed = [u["id"] for u in live if out[u["id"]] != u["asr"]["text"]]
    tag = "_noctx" if a.no_context else ""
    lines = [f"# Qwen3-ASR 逐句重识别{'（无上下文）' if a.no_context else '（带上下文）'}：{d['name']}", "",
             f"> 分句、说话人来自 v4 + 本地 ASR；文字由云端 {a.model} 对每句录音重新识别。标 ✎ 的句子和本地识别不同（下一行是本地识别）。", ""]
    for u in live:
        m, s = divmod(int(u["start"]), 60)
        mark = " ✎" if u["id"] in changed else ""
        lines.append(f"`{m:02d}:{s:02d}` **{_spk(u['speaker'])}**：「{out[u['id']]}」{mark} <!-- {u['id']} -->")
        if mark:
            lines.append(f"> 本地识别：「{u['asr']['text']}」")
    md = p.with_name(f"{d['name']}_qwen3asr{tag}.md")
    md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    p.with_name(f"{d['name']}_qwen3asr{tag}.json").write_text(json.dumps(
        {"model": a.model, "context": not a.no_context, "repaired": out, "emotion": emos, "changed": changed,
         "failed": fails}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{len(live)} 句，和本地识别不同 {len(changed)} 句，失败 {len(fails)} 句，用时 {time.time() - t0:.0f} s")
    for f in fails[:5]:
        print("  ", f)
    print(f"已写出 {md}")


if __name__ == "__main__":
    main()
