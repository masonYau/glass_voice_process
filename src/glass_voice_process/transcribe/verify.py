"""第 6 步：校验。从写出的转写稿（.md）里取回每句的原话，与第 2 步的识别结果逐字比对。

每句一行，行尾带 <!-- uNNN -->。取出该行所有「…」里的文字并拼接，去掉 ⟦⟧ 和脚注 [^n]，应当：
  1. 与 asr.text（Paraformer 字词 + 标点）完全相同；
  2. 去掉标点后与 Paraformer 原始输出的字词逐一相同。
另外检查：每个非空句都在稿中出现且只出现一次；顺序一致；不确定标记数量与识别结果一致；
舞台说明（引号外的部分）里不含原话片段。
"""
from __future__ import annotations

import re

from .asr import units

_LINE_ID = re.compile(r"<!--\s*(u\d+)\s*-->\s*$")
_QUOTE = re.compile(r"「([^「」]*)」")
_FOOT = re.compile(r"\[\^\d+\]")


def extract(md: str) -> list[tuple[str, str, int, str]]:
    """返回 [(id, 原话, 不确定标记数, 引号外文本)]。"""
    out = []
    for line in md.splitlines():
        m = _LINE_ID.search(line)
        if not m:
            continue
        body = line[:m.start()]
        qs = _QUOTE.findall(body)
        words = "".join(qs)
        n_unc = words.count("⟦")
        words = _FOOT.sub("", words).replace("⟦", "").replace("⟧", "")
        outside = _QUOTE.sub("", body)
        out.append((m.group(1), words, n_unc, outside))
    return out


def verify(md: str, utts) -> dict:
    """utts：Utterance 列表，或 transcript.json 里的 utterances（dict 列表）。"""
    get = (lambda u, k: u[k]) if utts and isinstance(utts[0], dict) else (lambda u, k: getattr(u, k))
    ref = {get(u, "id"): get(u, "asr") for u in utts}
    order = [get(u, "id") for u in utts]
    rows = extract(md)
    errors, seen = [], {}
    for uid, words, n_unc, outside in rows:
        seen[uid] = seen.get(uid, 0) + 1
        a = ref.get(uid)
        if a is None:
            errors.append({"id": uid, "error": "稿中出现了识别结果里没有的句子"})
            continue
        if a.get("empty"):
            if words:
                errors.append({"id": uid, "error": "识别为空的句子在稿中出现了文字", "got": words})
            continue
        if words != a["text"]:
            errors.append({"id": uid, "error": "原话与识别结果不一致", "expected": a["text"], "got": words})
        elif units(words) != a["units"]:
            errors.append({"id": uid, "error": "去标点后与 Paraformer 原始字词不一致",
                           "expected": " ".join(a["units"]), "got": " ".join(units(words))})
        n_ref = sum(1 for x in a.get("uncertain", []) if x["unit_end"] > x["unit_start"])
        if n_unc != n_ref:
            errors.append({"id": uid, "error": f"不确定标记数量 {n_unc}，应为 {n_ref}"})
        o = units(re.sub(r"<!--.*?-->|`[^`]*`|\*\*[^*]*\*\*", "", outside))
        for other in ref.values():
            us = other.get("units") or []
            if len(us) >= 4 and _contains(o, us, 4):
                errors.append({"id": uid, "error": "舞台说明中出现了原话片段"})
                break
    for uid in order:
        if seen.get(uid, 0) == 0:
            errors.append({"id": uid, "error": "该句未出现在稿中"})
        elif seen[uid] > 1:
            errors.append({"id": uid, "error": f"该句出现了 {seen[uid]} 次"})
    got_order = [r[0] for r in rows if r[0] in ref]
    if got_order != [x for x in order if x in seen]:
        errors.append({"id": None, "error": "句子顺序与时间线不一致"})
    n_unc_total = sum(r[2] for r in rows)
    return {"ok": not errors, "utterances": len(rows),
            "checked_words": sum(len(ref[r[0]].get("units") or []) for r in rows if r[0] in ref),
            "uncertain_marks": n_unc_total, "errors": errors}


def _contains(hay, needle_src, n):
    grams = {tuple(needle_src[i:i + n]) for i in range(len(needle_src) - n + 1)}
    return any(tuple(hay[i:i + n]) in grams for i in range(len(hay) - n + 1))
