"""第 5 步：组稿。把结构化时间线交给"作者"，只写舞台说明（场景、语气、动作），不碰原话。

作者（composer）可换：
  rules        规则：直接用第 3、4 步的标签拼舞台说明（默认，不需要大模型）
  openai       本机 OpenAI 兼容接口（Ollama / llama.cpp server / LM Studio 等）的文本大模型
  transformers 本机 transformers 文本模型目录（如 Qwen2.5-3B-Instruct）
  omni         本机 Qwen2.5-Omni（transformers），把关键句的音频一起给模型听

无论哪种作者，程序都只接收每句的 manner（说话方式）和 after（句后动作）两个短字段；
原话由程序从第 2 步结果原样填入。大模型给出的字段若过长、带引号、或含有原话片段，就丢弃并退回规则结果。
"""
from __future__ import annotations

import json
import re
from urllib.parse import urlparse

from .asr import units
from .scene import scene_at

MAX_FIELD = 20
EMO_MIN_CONF = 0.8   # 规则作者只写出置信度 ≥ 此值的情绪（emotion2vec 在低信噪比的实采上偏向给出非"平静"）


def speaker_name(sp: str) -> str:
    if sp == "wearer":
        return "佩戴者"
    m = re.fullmatch(r"partner_(\d+)", sp)
    return f"对话者{m.group(1)}" if m else sp


# ---------------------------------------------------------------- 规则作者
def rules_directions(u, roles) -> dict:
    lab = u.labels
    manner = []
    if roles.get(u.speaker, {}).get("role") == "旁人":
        manner.append("旁人")
    emo = lab.get("emotion") or {}
    if emo.get("label") and emo["label"] != "平静" and (emo.get("conf") is None or emo["conf"] >= EMO_MIN_CONF):
        manner.append(emo["label"])
    ds = [d for d in lab.get("descriptors", []) if d["kind"] != "pause"]
    turn = [d for d in ds if d["kind"] == "turn"]
    other = sorted([d for d in ds if d["kind"] != "turn"], key=lambda d: -d["conf"])[:2]
    manner += [d["text"] for d in turn + other]
    if u.overlap and not turn:
        manner.append("与" + "、".join(speaker_name(s) for s, _ in u.overlap_with) + "同时说" if u.overlap_with
                      else "有重叠")
    after = [e["label"] for e in lab.get("events", []) if e["label"] in ("笑", "咳嗽", "哭腔", "打喷嚏")]
    return {"manner": "，".join(manner), "after": "，".join(after), "source": "rules"}


# ---------------------------------------------------------------- 大模型作者
PROMPT = """你是对话转写稿的舞台说明撰写者。下面是一段录音的结构化时间线（JSON），每句有 id、说话人、时间、原话 text，以及程序从音频算出的标签（情绪、韵律描述、事件、是否重叠、场景），每个标签带置信度。

任务：为每一句写两个简短的中文舞台说明字段：
- manner：说话方式/语气，如"平静，语速偏慢""略显不耐烦，插话""犹豫"，不超过 12 个字
- after：句后的动作或声音，如"轻笑""叹气"，没有就留空（不是复述这句话）

严格要求：
1. 只能依据给出的标签和上下文推断；置信度低的标签不要写成确定的事实。
2. 不得复述、改写、补充或翻译原话；字段里不能出现原话中的任何词句，不能带引号。
3. 只输出一个 JSON 对象：{"u001": {"manner": "...", "after": ""}, ...}，覆盖所有给出的 id，不要输出其他内容。

时间线：
"""


AUDIO_HINT = ("前面按 [id 的音频] 附有每一句的录音。请以录音本身为主判断说话方式和语气，以及句后有没有笑、叹气、"
              "咳嗽等声音；下面程序算出的标签只作参考，和你听到的不一致时以录音为准。\n\n")


def _timeline_json(utts, roles, scenes):
    items = []
    for u in utts:
        if u.asr.get("empty"):
            continue
        lab = u.labels
        sc = scene_at(scenes, u.start) if scenes else None
        items.append({
            "id": u.id, "speaker": speaker_name(u.speaker),
            "role": roles.get(u.speaker, {}).get("role"),
            "t": [round(u.start, 1), round(u.end, 1)], "text": u.asr["text"],
            "emotion": {k: lab.get("emotion", {}).get(k) for k in ("label", "conf")},
            "prosody": [[d["text"], d["conf"]] for d in lab.get("descriptors", [])],
            "events": [e["label"] for e in lab.get("events", [])],
            "overlap": u.overlap, "scene": None if sc is None else [sc["scene"], sc["conf"]]})
    return items


def _leaks(field: str, utts, n: int = 3) -> bool:
    """字段里是否出现了任何一句原话中连续 n 个字/词。"""
    f = units(field)
    if len(f) < n:
        return False
    grams = {tuple(f[i:i + n]) for i in range(len(f) - n + 1)}
    for u in utts:
        us = u.asr.get("units") or []
        for i in range(len(us) - n + 1):
            if tuple(us[i:i + n]) in grams:
                return True
    return False


def validate(field, utts) -> str | None:
    if field is None:
        return ""
    if not isinstance(field, str):
        return None
    f = field.strip().strip("（）()")
    if len(f) > MAX_FIELD or re.search(r"[「」『』“”\"']", f) or "\n" in f or _leaks(f, utts):
        return None
    return f


def _parse_json(text):
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        raise ValueError("模型没有返回 JSON")
    return json.loads(m.group(0))


class OpenAIChat:
    """本机 OpenAI 兼容接口。默认只允许 localhost，避免录音转写内容被发到云端。"""

    def __init__(self, base_url="http://127.0.0.1:11434/v1", model="qwen2.5:3b", allow_remote=False, timeout=600):
        host = urlparse(base_url).hostname
        if not allow_remote and host not in ("localhost", "127.0.0.1", "::1"):
            raise ValueError(f"composer=openai 只允许本机地址（当前 {host}）。确需远程请显式 allow_remote=True。")
        self.base_url, self.model, self.timeout = base_url.rstrip("/"), model, timeout
        self.name = f"openai:{model}@{host}"

    def __call__(self, prompt, audio=None):
        import urllib.request
        body = json.dumps({"model": self.model, "temperature": 0.2, "response_format": {"type": "json_object"},
                           "messages": [{"role": "user", "content": prompt}]}).encode()
        req = urllib.request.Request(self.base_url + "/chat/completions", body, {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            return json.loads(r.read())["choices"][0]["message"]["content"]


class TransformersChat:
    def __init__(self, model_path, max_new_tokens=1500):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(model_path)
        self.m = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype="auto")
        self.max_new_tokens = max_new_tokens
        self.name = f"transformers:{model_path}"

    def __call__(self, prompt, audio=None):
        msgs = [{"role": "user", "content": prompt}]
        ids = self.tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt")
        out = self.m.generate(ids, max_new_tokens=self.max_new_tokens, do_sample=False)
        return self.tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True)


class OmniChat:
    """Qwen2.5-Omni（只用 thinker 出文本）。audio：[(id, ndarray 16k)]，随提示一起给模型听。"""

    def __init__(self, model_path, max_new_tokens=1500):
        from transformers import Qwen2_5OmniProcessor, Qwen2_5OmniThinkerForConditionalGeneration
        self.proc = Qwen2_5OmniProcessor.from_pretrained(model_path)
        self.m = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(model_path, torch_dtype="auto")
        self.max_new_tokens = max_new_tokens
        self.name = f"omni:{model_path}"

    def __call__(self, prompt, audio=None):
        content = []
        for uid, y in audio or []:
            content += [{"type": "text", "text": f"[{uid} 的音频]"}, {"type": "audio", "audio": y}]
        content.append({"type": "text", "text": prompt})
        conv = [{"role": "user", "content": content}]
        text = self.proc.apply_chat_template(conv, add_generation_prompt=True, tokenize=False)
        auds = [y for _, y in audio or []] or None
        inp = self.proc(text=text, audio=auds, sampling_rate=16000, return_tensors="pt", padding=True)
        out = self.m.generate(**inp, max_new_tokens=self.max_new_tokens, do_sample=False)
        return self.proc.batch_decode(out[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)[0]


class CloudOmniChat:
    """云端 Qwen-Omni（阿里云百炼，OpenAI 兼容接口），把关键句的音频连同时间线一起发给模型。

    会把音频和转写内容发到云端，所以必须显式 allow_remote=True；API Key 从环境变量读取（默认 DASHSCOPE_API_KEY），
    不写进代码或配置文件。实采录音按项目规定不得上传，命令行会拒绝路径中含"用户侧实采"的输入。"""

    def __init__(self, model="qwen3.8-omni-flash", base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
                 api_key_env="DASHSCOPE_API_KEY", allow_remote=False, timeout=600, reasoning_effort="none"):
        import os
        if not allow_remote:
            raise ValueError("composer=cloud-omni 会把音频和文字发到云端，需要显式 allow_remote=True（命令行 --allow-cloud）")
        self.key = os.environ.get(api_key_env)
        if not self.key:
            raise ValueError(f"缺少环境变量 {api_key_env}（百炼 API Key）")
        self.base_url, self.model, self.timeout, self.effort = base_url.rstrip("/"), model, timeout, reasoning_effort
        self.name = f"cloud-omni:{model}@{urlparse(base_url).hostname}"

    @staticmethod
    def _wav_b64(y):
        import base64
        import io as _io

        import numpy as np
        import soundfile as sf
        buf = _io.BytesIO()
        sf.write(buf, np.clip(y, -1, 1).astype(np.float32), 16000, format="WAV", subtype="PCM_16")
        return "data:audio/wav;base64," + base64.b64encode(buf.getvalue()).decode()

    def __call__(self, prompt, audio=None):
        import urllib.request
        content = []
        for uid, y in audio or []:
            content += [{"type": "text", "text": f"[{uid} 的音频]"},
                        {"type": "input_audio", "input_audio": {"data": self._wav_b64(y), "format": "wav"}}]
        content.append({"type": "text", "text": prompt})
        body = {"model": self.model, "messages": [{"role": "user", "content": content}], "modalities": ["text"],
                "stream": False, "temperature": 0.2, "response_format": {"type": "json_object"}}
        if self.effort is not None:
            body["reasoning_effort"] = self.effort
        req = urllib.request.Request(self.base_url + "/chat/completions", json.dumps(body).encode(),
                                     {"Content-Type": "application/json", "Authorization": f"Bearer {self.key}"})
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            return json.loads(r.read())["choices"][0]["message"]["content"]


def make_composer(kind="rules", **kw):
    if kind == "rules":
        return None
    if kind == "openai":
        return OpenAIChat(**kw)
    if kind == "transformers":
        return TransformersChat(**kw)
    if kind == "omni":
        return OmniChat(**kw)
    if kind == "cloud-omni":
        return CloudOmniChat(**kw)
    raise ValueError(f"未知 composer：{kind}")


def compose(utts, roles, scenes, llm=None, chunk=12, audio_for=None, log=print, retries=2) -> dict:
    """为每句写 u.directions。返回 {"composer": 名称, "rejected": [...]}。

    一批里模型没返回 JSON、或漏掉了某些句子时，把这些句子拆成更小的批再问，最多 retries 轮；仍失败的用规则结果。"""
    for u in utts:
        u.directions = rules_directions(u, roles)
    info = {"composer": "rules", "rejected": [], "calls": 0}
    if llm is None:
        return info
    info["composer"] = llm.name
    live = [u for u in utts if not u.asr.get("empty")]
    todo = [live[i:i + chunk] for i in range(0, len(live), chunk)]
    final_fail = {}
    for rnd in range(retries + 1):
        again = []
        for part in todo:
            tl = _timeline_json(part, roles, scenes)
            audio = audio_for(part) if audio_for else None
            info["calls"] += 1
            try:
                head = AUDIO_HINT if audio else ""
                got = _parse_json(llm(head + PROMPT + json.dumps(tl, ensure_ascii=False, indent=1), audio))
            except Exception as e:  # noqa: BLE001
                got, err = {}, f"批次失败：{e}"
            else:
                err = "缺少该句"
            missing = []
            for u in part:
                d = got.get(u.id)
                if not isinstance(d, dict):
                    missing.append(u)
                    final_fail[u.id] = err
                    continue
                final_fail.pop(u.id, None)
                man, aft = validate(d.get("manner"), utts), validate(d.get("after"), utts)
                bad = [k for k, v in (("manner", man), ("after", aft)) if v is None]
                if bad:   # 不合格的字段逐个退回规则结果，合格的保留
                    info["rejected"].append({"id": u.id, "fields": bad, "reason": "字段过长/带引号/含原话片段", "raw": d})
                if len(bad) == 2:
                    continue
                rules = u.directions
                u.directions = {"manner": rules["manner"] if man is None else man,
                                "after": rules["after"] if aft is None else aft,
                                "source": llm.name if not bad else f"{llm.name}（{'/'.join(bad)} 退回规则）",
                                "rules": rules}
            if missing:
                half = max(1, (len(missing) + 1) // 2)
                again += [missing[j:j + half] for j in range(0, len(missing), half)]
        if not again:
            break
        if rnd < retries:
            log(f"[compose] {sum(map(len, again))} 句没有拿到可用结果，拆小批重试（第 {rnd + 1} 轮）")
        todo = again
    info["rejected"] += [{"id": k, "reason": v} for k, v in final_fail.items()]
    return info


# ---------------------------------------------------------------- 输出文本
def _fmt_t(t):
    m, s = divmod(int(t), 60)
    return f"{m:02d}:{s:02d}"


def _quoted(u, notes):
    """把原话放进「」，不确定处用 ⟦⟧ 标出并加脚注；长停顿处把引号断开插入舞台说明。"""
    a = u.asr
    us = a["units"]
    text = a["text"]
    # 在带标点文本里定位每个单位的字符区间
    pos, k = [], 0
    for x in us:
        m = re.compile(re.escape(x), re.I).search(text, k)
        if m is None:
            return "「" + text + "」"
        pos.append((m.start(), m.end()))
        k = m.end()
    marks = {}  # 字符位置 → 插入文本（按位置从后往前插）
    for un in a.get("uncertain", []):
        if un["unit_end"] <= un["unit_start"]:
            continue
        s, e = pos[un["unit_start"]][0], pos[un["unit_end"] - 1][1]
        pn, an = a.get("primary_name", "Paraformer"), a.get("alt_name", "SenseVoice")
        notes.append(f"{u.id} {_fmt_t(u.start)} {speaker_name(u.speaker)}：{pn}「{un['paraformer']}」，"
                     f"{an} 听成「{un['sensevoice'] or '（无）'}」")
        marks.setdefault(s, []).append("⟦")
        marks.setdefault(e, []).insert(0, f"⟧[^{len(notes)}]")
    ut = a.get("unit_times") or []
    if ut and len(ut) == len(us):
        for d in u.labels.get("descriptors", []):
            if d["kind"] != "pause":
                continue
            j = next((j for j, t in enumerate(ut) if t >= d["t"]), None)
            if j and 0 < j < len(us):
                cut = pos[j][0]
                # 停顿前的标点留在前半句
                prev_end = pos[j - 1][1]
                while prev_end < cut and text[prev_end] in "，。？！、；：,.?!;:… ":
                    prev_end += 1
                marks.setdefault(prev_end, []).append(f"」（{d['text']}）「")
    out, last = [], 0
    for p in sorted(marks):
        out.append(text[last:p])
        out.extend(marks[p])
        last = p
    out.append(text[last:])
    return "「" + "".join(out) + "」"


def render(name, utts, roles, scenes, info, asr_info="", words_source=None) -> str:
    ws = words_source or "Paraformer-zh，SenseVoice 交叉校验"
    lines = [f"# 对话转写：{name}", "",
             f"> 原话只来自语音识别（{ws}）{asr_info}；舞台说明作者：{info['composer']}，"
             "不改动原话。⟦⟧ 为两个识别模型不一致之处，见文末脚注，需人工复核。", ""]
    who = [f"{speaker_name(sp)}：{r['role']}（置信度 {r['conf']}）" for sp, r in roles.items() if sp != "wearer"]
    if who:
        lines += ["> 说话人：" + "；".join(who), ""]
    notes, cur_scene = [], None
    for u in utts:
        sc = scene_at(scenes, u.start) if scenes else None
        if sc and sc["scene"] != cur_scene:
            cur_scene = sc["scene"]
            lines += ["", f"[场景：{cur_scene}]（{_fmt_t(sc['start'])} 起，置信度 {sc['conf']}）", ""]
        d = u.directions or {}
        man = f"（{d['manner']}）" if d.get("manner") else ""
        head = f"`{_fmt_t(u.start)}` **{speaker_name(u.speaker)}**{man}"
        if u.asr.get("empty"):
            lines.append(f"{head}：（听不清，{u.dur:.1f} s）<!-- {u.id} -->")
            continue
        aft = f"（{d['after']}）" if d.get("after") else ""
        lines.append(f"{head}：{_quoted(u, notes)}{aft} <!-- {u.id} -->")
    if notes:
        lines += ["", "---", ""] + [f"[^{i + 1}]: {n}" for i, n in enumerate(notes)]
    return "\n".join(lines) + "\n"
