"""实验：让本机大模型根据整段对话上下文，修正每句的识别错误，输出"修改版"。

注意：修改版里的字可能来自大模型，不再是"原话只来自 ASR"。逐字稿（*_transcript.md）保持不变，
修改版单独写到 *_repaired.md / *_repaired.json，并标出改动了哪些句子。

用法
  python tools/llm_repair.py outputs/input-07_transcript.json            # 写出 input-07_repaired.md / .json
  python tools/llm_repair.py a_transcript.json b_transcript.json --model qwen2.5:3b
只连接本机 Ollama（默认 http://127.0.0.1:11434），不会把内容发到别处。
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
import urllib.request
from difflib import SequenceMatcher
from pathlib import Path
from urllib.parse import urlparse

PROMPT_STRICT = """你是中文口语对话转写稿的校对员。下面是一段多人对话的语音识别结果（JSON），按时间顺序排列。
每句有：id、说话人、text（主识别 Paraformer 的结果）、alt（第二个识别模型 SenseVoice 的结果）。
录音环境嘈杂，对话者声音很小，识别错误较多。

任务：通读整段对话，依据上下文语义，修正每句中的识别错误，给出每句修改后的文字。

只允许修这三类错误：
1. 同音或近音字词错误；
2. text 和 alt 不一致处，选出符合上下文的一个；
3. 因噪声多出或漏掉的个别字。

严格禁止：
- 润色、改写、调整语序、换成同义词；
- 删除口语词和语气词（嗯、呃、啊、那个、就是、然后）、重复和口误；
- 补全没说完的句子，纠正说话人自己的语法、方言或用词；
- 根据常识猜测说话人本来想说什么。
没把握的地方保持 text 原样；大多数句子不需要修改。保留原有标点。

只输出一个 JSON 对象，键是 id，值是该句修改后的文字，覆盖所有给出的 id（不需要修改的也原样给出）：
{"u001": "……", "u002": "……"}

{context}对话：
"""


PROMPT_LOOSE = """你是中文对话整理员。下面是用智能眼镜录下的一段对话的语音识别结果（JSON），按时间顺序排列。
"佩戴者"是戴眼镜的人，离麦克风很近，识别比较准；"对话者"离得远、声音很小，识别错误很多，
有的句子只识别出零散的字词。每句有：id、说话人、text（主识别结果）、alt（第二个识别模型的结果）、
reliability（两个识别结果的一致程度：高 / 中 / 低，低表示这句很可能识别错了）。

任务：通读整段对话，理解大家在聊什么，然后给出每句整理后的文字，使整段对话通顺、可读。

做法：
1. 佩戴者的话基本可信，只修明显的同音字错误；
2. 对话者的话：结合 text、alt，以及佩戴者前后的回应（佩戴者怎么接话、问了什么、复述了什么），
   推测对话者实际说的内容，把识别错的、残缺的部分补成通顺的句子；
3. 可以去掉无意义的重复、口吃和多余的语气词，让句子通顺；
4. 推测要有依据：只能根据这段对话里出现的信息推测，不要引入对话中没有的新话题、人名、数字或事实；
   实在无法判断的句子，保留能确定的部分，不要编造；
5. 不要合并或拆分句子，不要把一句话改到另一个说话人名下。

只输出一个 JSON 对象，键是 id，值是该句整理后的文字，覆盖所有给出的 id：
{"u001": "……", "u002": "……"}

{context}对话：
"""

PROMPT_AUDIO = """你是中文口语对话转写稿的校对员。下面是用智能眼镜录下的一段对话。每句先给出"[id 的音频]"和这句的录音，
最后给出这些句子的语音识别结果（JSON）：id、说话人、text（主识别结果）、alt（第二个识别模型的结果）。
"佩戴者"离麦克风很近，"对话者"离得远、声音很小，识别错误较多。

任务：逐句认真听录音，以你听到的内容为准，修正 text 中的识别错误，给出每句修正后的文字。

要求：
1. 以音频为准：听到的和 text 不一样时，按听到的改；text 和 alt 都可以参考；
2. 听不清的地方保持 text 原样，不要猜；
3. 保留口语原貌：语气词（嗯、呃、啊、那个、就是）、重复、口误都要保留，不要润色、不要调整语序；
4. 只写这句话本身说的内容，不要把别的句子的内容挪进来；保留原有标点风格。

只输出一个 JSON 对象，键是 id，值是该句修正后的文字，覆盖所有给出的 id（不需要修改的也原样给出）：
{"u001": "……", "u002": "……"}

{context}识别结果：
"""

PROMPTS = {"strict": PROMPT_STRICT, "loose": PROMPT_LOOSE, "audio": PROMPT_AUDIO}


def chat(url, model, prompt, num_ctx=8192, timeout=1800):
    host = urlparse(url).hostname
    if host not in ("localhost", "127.0.0.1", "::1"):
        raise ValueError(f"只允许本机地址（当前 {host}）")
    body = json.dumps({"model": model, "stream": False, "format": "json",
                       "options": {"temperature": 0.1, "num_ctx": num_ctx},
                       "messages": [{"role": "user", "content": prompt}]}).encode()
    req = urllib.request.Request(url.rstrip("/") + "/api/chat", body, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())["message"]["content"]


def _items(utts):
    out = []
    for u in utts:
        a = u["asr"]
        sp = "佩戴者" if u["speaker"] == "wearer" else u["speaker"].replace("partner_", "对话者")
        ag = a.get("agreement", 1.0)
        out.append({"id": u["id"], "speaker": sp, "text": a["text"], "alt": a.get("sensevoice_itn") or a.get("sensevoice", ""),
                    "reliability": "高" if ag >= 0.9 else ("中" if ag >= 0.7 else "低")})
    return out


def repair(utts, url, model, chunk=30, ctx_n=6, log=print, style="strict", cloud=None, audio_of=None, workers=1):
    """分批（每批 chunk 句，前面附 ctx_n 句只读上下文）。返回 {id: 修改后文字}。
    cloud：CloudOmniChat 实例时走云端，audio_of(u) 给出每句音频一起发送；workers：并发批数。"""
    from concurrent.futures import ThreadPoolExecutor
    live = [u for u in utts if not u["asr"].get("empty")]
    jobs = []
    for i in range(0, len(live), chunk):
        part, prev = live[i:i + chunk], live[max(0, i - ctx_n):i]
        ctx = ""
        if prev:
            ctx = "前文（只作上下文，不要输出这些句子）：\n" + json.dumps(_items(prev), ensure_ascii=False) + "\n\n"
        jobs.append((i // chunk + 1, part,
                     PROMPTS[style].replace("{context}", ctx) + json.dumps(_items(part), ensure_ascii=False, indent=1)))

    def run(job):
        k, part, prompt = job
        t = time.time()
        got = {}
        for attempt in range(3):     # 失败重试两次
            try:
                if cloud is not None:
                    raw = cloud(prompt, [(u["id"], audio_of(u)) for u in part] if audio_of else None)
                else:
                    raw = chat(url, model, prompt)
                got = _first_json(raw)
                break
            except Exception as e:  # noqa: BLE001
                log(f"  第 {k} 批第 {attempt + 1} 次失败（{e}）" + ("，重试" if attempt < 2 else "，保持原样"))
        log(f"  第 {k} 批 {len(part)} 句，{time.time() - t:.0f} s")
        return part, got

    out = {}
    with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        for part, got in ex.map(run, jobs):
            for u in part:
                v = got.get(u["id"])
                out[u["id"]] = v.strip() if isinstance(v, str) and v.strip() else u["asr"]["text"]
    return out


def _first_json(raw):
    """取输出里第一个完整的 JSON 对象（模型有时在后面多输出内容）。"""
    i = raw.index("{")
    obj, _ = json.JSONDecoder().raw_decode(raw[i:])
    if not isinstance(obj, dict):
        raise ValueError("不是 JSON 对象")
    return obj


def _sim(a, b):
    return SequenceMatcher(None, a, b, autojunk=False).ratio()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="+", help="*_transcript.json")
    ap.add_argument("--url", default="http://127.0.0.1:11434")
    ap.add_argument("--model", default="qwen2.5:3b")
    ap.add_argument("--chunk", type=int, default=30)
    ap.add_argument("--style", choices=["strict", "loose", "audio"], default="strict",
                    help="strict：只修识别错误；loose：可依据佩戴者的话推测对话者内容，并让句子通顺；"
                         "audio：云端 Omni 听每句录音修正（需 --cloud-omni）")
    ap.add_argument("--cloud-omni", action="store_true", help="用阿里云百炼 Qwen-Omni（会上传音频和文字）")
    ap.add_argument("--audio", help="audio 模式：原始录音文件（按每句时间截取片段上传）")
    ap.add_argument("--allow-cloud", action="store_true", help="确认允许上传云端")
    ap.add_argument("--allow-real-upload", action="store_true", help="连路径含「用户侧实采」的录音也上传")
    ap.add_argument("--workers", type=int, default=1, help="并发批数（云端建议 3）")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    cloud, audio_of = None, None
    if a.cloud_omni:
        if not a.allow_cloud:
            sys.exit("--cloud-omni 会把内容上传到阿里云，请加 --allow-cloud 确认")
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
        from glass_voice_process.privacy import private_paths
        from glass_voice_process.privacy import real_upload_allowed
        if private_paths(a.inputs + [a.audio]) and not (a.allow_real_upload or real_upload_allowed()):
            sys.exit("拒绝：实采录音按项目规定不得上传云端（确需上传请加 --allow-real-upload）")
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
        from glass_voice_process.transcribe.compose import CloudOmniChat
        a.model = a.model if a.model != "qwen2.5:3b" else "qwen3.8-omni-flash"
        cloud = CloudOmniChat(model=a.model, allow_remote=True)
        if a.style == "audio":
            if not a.audio:
                sys.exit("--style audio 需要 --audio 原始录音")
            from glass_voice_process.audio import load_audio
            from glass_voice_process.transcribe import timeline
            x = load_audio(a.audio)
            audio_of = lambda u: timeline.clip(x, timeline.Utterance(u["id"], u["speaker"], u["start"], u["end"]))
    elif a.style == "audio":
        sys.exit("--style audio 需要 --cloud-omni（本地模型听不了音频）")
    for f in a.inputs:
        p = Path(f)
        d = json.loads(p.read_text(encoding="utf-8"))
        name = d["name"]
        print(f"== {name}")
        t = time.time()
        fixed = repair(d["utterances"], a.url, a.model, a.chunk, style=a.style, cloud=cloud, audio_of=audio_of,
                       workers=a.workers)
        changed = [u for u in d["utterances"] if u["id"] in fixed and fixed[u["id"]] != u["asr"]["text"]]
        tag = ("" if a.style == "strict" else f"_{a.style}") + ("" if a.model == "qwen2.5:3b" else "_" + re.sub(r"[^0-9A-Za-z.]+", "-", a.model))
        lines = [f"# 修改版（{a.style}）：{name}", "",
                 f"> 由{'云端' if cloud else '本机'}大模型 {a.model} 根据{'录音和' if audio_of else ''}上下文修正识别错误，**字词可能来自大模型，不是原话**。"
                 f"原话请看逐字稿。标 ✎ 的句子被修改过（下一行是识别原文）。", ""]
        for u in d["utterances"]:
            sp = "佩戴者" if u["speaker"] == "wearer" else u["speaker"].replace("partner_", "对话者")
            m, s = divmod(int(u["start"]), 60)
            if u["asr"].get("empty"):
                continue
            new = fixed.get(u["id"], u["asr"]["text"])
            mark = " ✎" if new != u["asr"]["text"] else ""
            lines.append(f"`{m:02d}:{s:02d}` **{sp}**：「{new}」{mark} <!-- {u['id']} -->")
            if mark:
                lines.append(f"> 识别原文：「{u['asr']['text']}」")
        out_md = p.with_name(f"{name}_repaired{tag}.md")
        out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
        p.with_name(f"{name}_repaired{tag}.json").write_text(json.dumps(
            {"name": name, "model": a.model, "style": a.style, "repaired": fixed,
             "changed": [u["id"] for u in changed]}, ensure_ascii=False, indent=1), encoding="utf-8")
        sims = [_sim(u["asr"]["text"], fixed[u["id"]]) for u in changed]
        print(f"  改动 {len(changed)} / {len(fixed)} 句，被改句子与原文相似度中位数 "
              f"{sorted(sims)[len(sims) // 2] if sims else 1:.2f}，用时 {time.time() - t:.0f} s")
        print(f"  已写出 {out_md}")


if __name__ == "__main__":
    main()
