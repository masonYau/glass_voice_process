"""实验：Qwen3-ASR 的整段文字 + 整段平衡录音交给云端 Qwen-Omni，让它把文字切成句子，并标出每句的
起止时间、说话人（佩戴者 / 对话者）、语气。文字不许改：程序检查各句拼回去与原文逐字一致（去标点比较），
不一致的句子按原文纠正并记录。Omni 一次写不完时，从最后一句的结束时间起把剩余文字和对应录音再发一次。

用法
  python tools/omni_align_text.py 平衡录音.wav qwen3asr_whole.json -o 输出目录 --name 名称 --allow-cloud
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

PROMPT = """前面是用智能眼镜录下的一段对话录音（已做音量平衡，从第 {t0:.1f} 秒开始截取，下面的时间都以这段录音开头为 0）。
戴眼镜的人叫"佩戴者"，离麦克风很近；其他人叫"对话者"（多个对话者用"对话者1""对话者2"区分）。

下面是从这段录音开头说起的逐字转写（已经过校对，文字完全正确）。转写可能比这段录音长：只处理在这段录音里说出来的部分，
录音结束时还没说到的文字不要输出。
<<<
{text}
>>>

任务：边听录音，边把上面的转写从头开始按顺序切成句子，对每一句给出：
- start / end：这句话在录音里的起止时间（秒，一位小数）；
- speaker：谁说的；
- tone：语气或说话方式，不超过 10 个字，例如"平静""略显不耐烦""笑着说""犹豫""语速快"；
- text：这一句的文字。

严格要求：
1. text 必须原样照抄转写里的连续片段，一个字都不能增、删、改，标点也照抄；所有句子按顺序拼起来必须正好是上面转写的开头部分；
2. 按说话人轮换和句末标点切句，一个人连续说的长段可以按标点再切开；
3. 时间要尽量准，句子之间按时间先后排列。

只输出一个 JSON 对象：{{"sentences": [{{"start": 0.0, "end": 2.5, "speaker": "佩戴者", "tone": "平静", "text": "……"}}, ...]}}
"""


def _units(s):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from glass_voice_process.transcribe.asr import units
    return units(s)


def ask(a, key, y, text, t0):
    import soundfile as sf
    buf = io.BytesIO()
    sf.write(buf, y, 16000, format="MP3")
    data = "data:audio/mpeg;base64," + base64.b64encode(buf.getvalue()).decode()
    body = {"model": a.model, "stream": False, "modalities": ["text"], "temperature": 0.1,
            "reasoning_effort": "none", "response_format": {"type": "json_object"},
            "messages": [{"role": "user", "content": [
                {"type": "input_audio", "input_audio": {"data": data, "format": "mp3"}},
                {"type": "text", "text": PROMPT.format(t0=t0, text=text)}]}]}
    req = urllib.request.Request(a.base_url.rstrip("/") + "/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json", "Authorization": f"Bearer {key}"})
    last = None
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=1800) as r:
                resp = json.loads(r.read())
            raw = resp["choices"][0]["message"]["content"]
            i = min(k for k in (raw.find("{"), raw.find("[")) if k >= 0)
            obj, _ = json.JSONDecoder().raw_decode(raw[i:])
            sents = obj if isinstance(obj, list) else obj.get("sentences") or next(
                (v for v in obj.values() if isinstance(v, list)), [])
            return [s for s in sents if isinstance(s, dict)], raw
        except Exception as e:  # noqa: BLE001
            last = e
            print(f"  第 {attempt + 1} 次失败：{e}")
    raise last


def consume(full_units, pos, sent_text):
    """在原文单位序列 full_units[pos:] 开头匹配这句的单位，返回 (匹配到的结束位置, 是否逐字一致)。"""
    su = _units(sent_text)
    if not su:
        return pos, True
    if full_units[pos:pos + len(su)] == su:
        return pos + len(su), True
    # 不一致：在附近找最佳对齐，按原文推进
    win = full_units[pos:pos + len(su) + 20]
    m = SequenceMatcher(None, win, su, autojunk=False)
    blocks = [b for b in m.get_matching_blocks() if b.size]
    end = pos + (blocks[-1].a + blocks[-1].size if blocks else len(su))
    return min(end, len(full_units)), False


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("audio")
    ap.add_argument("text_json", help="qwen3_asr_whole.py 的输出 *_qwen3asr_whole.json")
    ap.add_argument("-o", "--out", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--model", default="qwen3.8-omni-flash")
    ap.add_argument("--base-url", default="https://dashscope.aliyuncs.com/compatible-mode/v1")
    ap.add_argument("--max-rounds", type=int, default=30)
    ap.add_argument("--window", type=float, default=60.0, help="每轮送给 Omni 的录音长度（秒），0 = 剩余全部")
    ap.add_argument("--allow-cloud", action="store_true")
    ap.add_argument("--allow-real-upload", action="store_true")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from glass_voice_process.audio import load_audio
    from glass_voice_process.privacy import is_private, real_upload_allowed
    if not a.allow_cloud:
        sys.exit("会把录音和文字上传到阿里云，请加 --allow-cloud 确认")
    if is_private(a.audio) and not (a.allow_real_upload or real_upload_allowed()):
        sys.exit("拒绝：实采录音按项目规定不得上传云端（确需上传请加 --allow-real-upload）")
    key = os.environ.get("DASHSCOPE_API_KEY") or sys.exit("缺少环境变量 DASHSCOPE_API_KEY")
    full = json.loads(Path(a.text_json).read_text(encoding="utf-8"))["text"]
    fu = _units(full)
    x = load_audio(a.audio)
    dur = len(x) / 16000
    # 原文单位 → 原文字符位置（用于把剩余文字原样切出来）
    import re
    from glass_voice_process.transcribe.asr import PUNCT, _UNIT
    spans = [(m.start(), m.end()) for m in _UNIT.finditer(full) if m.group() not in PUNCT]
    out, raws, pos, t0, t_start = [], [], 0, 0.0, time.time()
    for rnd in range(1, a.max_rounds + 1):
        if pos >= len(fu) or t0 >= dur - 0.5:
            break
        rest = full[spans[pos][0]:]
        t = time.time()
        t1 = dur if a.window <= 0 else min(dur, t0 + a.window)
        sents, raw = ask(a, key, x[int(t0 * 16000):int(t1 * 16000)], rest, t0)
        raws.append(raw)
        n_ok = n_fix = 0
        last_end = t0
        for s in sents:
            if pos >= len(fu):
                break
            p0 = pos
            pos, exact = consume(fu, pos, str(s.get("text", "")))
            if pos == p0:
                continue
            seg_text = full[spans[p0][0]:spans[pos - 1][1]]
            # 带上紧跟的标点
            j = spans[pos - 1][1]
            while j < len(full) and full[j] in PUNCT:
                j += 1
            seg_text = full[spans[p0][0]:j]
            try:
                st, en = float(s.get("start", 0)) + t0, float(s.get("end", 0)) + t0
            except (TypeError, ValueError):
                st, en = last_end, last_end
            out.append({"start": round(st, 1), "end": round(en, 1), "speaker": s.get("speaker", "?"),
                        "tone": s.get("tone", ""), "text": seg_text, "omni_text_exact": exact, "round": rnd})
            last_end = max(last_end, en)
            n_ok += exact
            n_fix += not exact
        print(f"  第 {rnd} 轮：从 {t0:.0f}s 起，返回 {len(sents)} 句，逐字一致 {n_ok}、按原文纠正 {n_fix}，"
              f"已覆盖 {pos}/{len(fu)} 字，{time.time() - t:.0f} s")
        if not sents:
            if a.window > 0 and t1 < dur:     # 这一窗没人说话，跳到下一窗
                t0 = t1
                continue
            break
        # 下一轮从本轮最后一句结束处开始；若本轮最后一句已贴近窗尾，退回 1 秒避免切断
        t0 = max(t0 + 1.0, min(last_end, t1) - (1.0 if t1 - last_end < 2 else 0.0))
    covered = pos
    od = Path(a.out)
    od.mkdir(parents=True, exist_ok=True)
    (od / f"{a.name}_omni_align.json").write_text(json.dumps(
        {"model": a.model, "audio": str(a.audio), "text_source": a.text_json, "sentences": out,
         "covered_units": covered, "total_units": len(fu), "raw": raws}, ensure_ascii=False, indent=1), encoding="utf-8")
    lines = [f"# Qwen3-ASR 文字 + Omni 定时间 / 说话人 / 语气：{a.name}", "",
             "> 文字全部来自 Qwen3-ASR 整段识别（程序保证逐字一致）；时间、说话人、语气由 Omni 听录音给出。"
             f"覆盖 {covered}/{len(fu)} 字。", ""]
    for s in out:
        m, sec = divmod(int(s["start"]), 60)
        tone = f"（{s['tone']}）" if s.get("tone") else ""
        flag = "" if s["omni_text_exact"] else " ⚠"
        lines.append(f"`{m:02d}:{sec:02d}` **{s['speaker']}**{tone}：「{s['text']}」{flag}")
    if covered < len(fu):
        lines += ["", f"> 未覆盖的文字：{full[spans[covered][0]:]}"]
    (od / f"{a.name}_omni_align.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"共 {len(out)} 句，覆盖 {covered}/{len(fu)} 字，用时 {time.time() - t_start:.0f} s")
    print(f"已写出 {od / f'{a.name}_omni_align.md'}")


if __name__ == "__main__":
    main()
