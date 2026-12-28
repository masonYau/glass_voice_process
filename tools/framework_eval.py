"""给各框架文字稿评分。参考：外部听写稿（GPT 听写，非独立人工标准）与核对点列表。

指标
  核对点   由大模型裁判逐点判 + 正确 / ~ 部分 / x 错义 / - 遗漏；先用已有人工（codex）判定校准裁判，报告一致率
  CER      清晰男声抽样；06 为全文对听写稿
  说话人   与听写稿对齐上的字里，标签正确的比例（男声=佩戴者，女声=对话者）
  时间     每句起点与听写稿起点之差（中位数、超过 5 s 的比例）
  多写     现场部分里，听写稿没有的字数（可能是编造，也可能是听写稿漏记）
用法  python tools/framework_eval.py eval.json 输出目录 --allow-cloud
"""
from __future__ import annotations
import argparse, json, os, re, statistics, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from framework_bench import DASH, Client, chat_text, fmt_utts  # noqa: E402
from framework_fuse_whole import load_any  # noqa: E402

JUDGE = """你是转写质检员。下面是一份录音的机器转写稿，以及一组核对点（id、大致时间、应听到的内容）。
对每个核对点，在转写稿里按上下文和先后顺序找对应的那句话，只判断核对点写出的意思是否被转写出来：
"+" 核心意思正确（近义、同音代词、语气词不同、粤语写成意思相同的普通话都算正确）
"~" 只保留了部分信息，或有局部偏差
"x" 有对应的文字，但核心意思错了
"-" 没有对应的文字
注意：转写稿的时间可能偏移，甚至没有时间，以内容顺序为准；核对点里的省略号、“［听不清］”和被隐去的号码不评；说话人标签对错不评；不要因为别处出现相同的词就算命中。

【转写稿】
{text}

【核对点】
{points}

只输出 JSON：{{"r": {{"id": "+", ...}}}}，每个 id 都要有。"""

TRAD = dict(zip("話問你乜嘢嘅係檢體況後書頭圖過這邊沒關係兩個電話號碼現時間題應來單發現幾喎錯諗唔起裏該講聽說誰為為麼樣對對從會給們決國際產東覺醫師媽啱遠還訂單記據麵實際總點點視頻讓",
                "话问你乜嘢嘅系检体况后书头图过这边没关系两个电话号码现时间题应来单发现几喎错谂唔起里该讲听说谁为为么样对对从会给们决国际产东觉医师妈啱远还订单记据面实际总点点视频让"))
NUM = dict(zip("0123456789幺", "零一二三四五六七八九一"))


def norm(s):
    s = re.sub(r"［[^］]*］|（[^）]*）|<[^>]*>", "", s)
    s = re.sub(r"[\W_]+", "", s)
    s = "".join(NUM.get(c, TRAD.get(c, c)) for c in s).replace("它", "他").replace("她", "他")
    return re.sub(r"[零一二三四五六七八九]{3,}", "", s)


def align(a, b):
    """返回 a 每个字对应 b 的下标（仅命中），以及编辑距离。"""
    n, m = len(a), len(b)
    D = np.zeros((n + 1, m + 1), np.int32)
    D[0] = np.arange(m + 1)
    A, B = np.array([ord(c) for c in a]), np.array([ord(c) for c in b])
    for i in range(1, n + 1):
        t = np.minimum(D[i - 1, 1:] + 1, D[i - 1, :-1] + (B != A[i - 1]))
        cur = np.concatenate([[i], t]) - np.arange(m + 1)
        D[i] = np.minimum.accumulate(cur) + np.arange(m + 1)
    i, j, hit = n, m, [None] * n
    while i and j:
        if D[i, j] == D[i - 1, j - 1] + (a[i - 1] != b[j - 1]):
            if a[i - 1] == b[j - 1]:
                hit[i - 1] = j - 1
            i, j = i - 1, j - 1
        elif D[i, j] == D[i - 1, j] + 1:
            i -= 1
        else:
            j -= 1
    return hit, int(D[n, m])


def fit_cer(ref, hyp):
    """ref 在 hyp 中最佳子串的编辑距离。"""
    prev = [0] * (len(hyp) + 1)
    for i, c in enumerate(ref, 1):
        cur = [i] + [0] * len(hyp)
        for j, d in enumerate(hyp, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (c != d))
        prev = cur
    return min(prev)


def read_draft(path):
    L, out = Path(path).read_text(encoding="utf-8").splitlines(), []
    for i, l in enumerate(L):
        m = re.match(r"\*\*(\d\d):(\d\d)　(\S+?)\*\*　(.*)", l)
        if m:
            g = L[i + 1] if i + 1 < len(L) and "普通话释义" in L[i + 1] else ""
            out.append({"t": int(m[1]) * 60 + int(m[2]), "who": m[3], "text": m[4].strip(), "gloss": g.strip("* ").replace("普通话释义", "").strip()})
    return out


def flat(us, key="text"):
    s, own = "", []
    for i, u in enumerate(us):
        t = norm(u[key]); s += t; own += [i] * len(t)
    return s, own


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config"); ap.add_argument("out")
    ap.add_argument("--judge", default="glm-5.4")
    ap.add_argument("--thinking", action="store_true"); ap.add_argument("--only", default="", help="只评这些系统，逗号分隔"); ap.add_argument("--tag", default="")
    ap.add_argument("--allow-cloud", action="store_true")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    C = json.loads(Path(a.config).read_text(encoding="utf-8"))
    if a.only:
        C["systems"] = {k: v for k, v in C["systems"].items() if any(k.startswith(x) for x in a.only.split(","))}
        C["gold"] = {k: v for k, v in C.get("gold", {}).items() if k in C["systems"]}
    out = Path(a.out); cl = Client(out / "cache_judge", os.environ.get("DASHSCOPE_API_KEY", ""), "")
    P, drafts = {}, {}
    for rec, c in C["recs"].items():
        drafts[rec] = read_draft(c["draft"])
        if c.get("points"):
            P[rec] = [{"id": f"p{i}", "t": p["t"], "q": p["q"], "j": p["j"], "gold": p["r"]} for i, p in enumerate(json.loads(Path(c["points"]).read_text(encoding="utf-8"))) if "?" not in p["r"]]
        else:
            P[rec] = [{"id": f"p{i}", "t": u["t"], "q": u["text"] + (f"（意思是：{u['gloss']}）" if u["gloss"] else ""), "j": 0}
                      for i, u in enumerate(drafts[rec]) if u["who"] in ("男声", "女声") and len(norm(u["text"])) >= 2]

    def utts(rec, name):
        p = C["systems"][name].get(rec)
        if not p:
            return None
        if p == "draft":
            return [{"start": u["t"], "end": u["t"], "speaker": {"男声": "佩戴者", "女声": "对话者1"}.get(u["who"], "背景声"), "text": u["text"]} for u in drafts[rec]]
        if p.endswith("_whole.json"):
            return [{"start": 0, "end": 0, "speaker": "", "text": json.loads(Path(p).read_text(encoding="utf-8"))["text"]}]
        return [u for u in load_any(p) if str(u.get("text") or "").strip()]

    def judge(job):
        rec, name, k, pts, us = job
        text = us[0]["text"] if len(us) == 1 else fmt_utts(us)
        body = {"model": a.judge, "temperature": 0, "enable_thinking": a.thinking, "max_tokens": 12000 if a.thinking else 2500, "response_format": {"type": "json_object"},
                "messages": [{"role": "user", "content": JUDGE.format(text=text, points="\n".join(f"{p['id']}  约{p['t']:.0f}秒  {p['q']}" for p in pts))}]}
        try:
            raw = chat_text(cl.post(DASH, body))
            r = json.loads(re.search(r"\{.*\}", raw, re.S).group(0)); r = r.get("r", r)
        except Exception as e:  # noqa: BLE001
            print("裁判失败", rec, name, k, str(e)[:160]); r = {}
        return rec, name, {p["id"]: str(r.get(p["id"], "?")).replace("×", "x") for p in pts}
    jobs, U = [], {}
    for name in C["systems"]:
        for rec in C["recs"]:
            us = utts(rec, name)
            if us is None or (name == C.get("draft_name") and not C["recs"][rec].get("points")):
                continue
            U[rec, name] = us
            for k in range(0, len(P[rec]), 28):
                jobs.append((rec, name, k, P[rec][k:k + 28], us))
    t = time.time(); V = {}
    if a.allow_cloud:
        with ThreadPoolExecutor(16) as ex:
            for rec, name, r in ex.map(judge, jobs):
                V.setdefault((rec, name), {}).update(r)
    print(f"裁判 {a.judge}：{len(jobs)} 次，{time.time() - t:.0f} s")
    G = C.get("gold", {})
    same = tot = 0
    for name, col in G.items():
        rec = "07"; g = {p["id"]: p["gold"][col].replace("×", "x") for p in P[rec]}; v = V[rec, name]
        s = sum(g[i] == v[i] for i in g); b = sum((g[i] == "+") == (v[i] == "+") for i in g); same += b; tot += len(g)
        print(f"校准 {name}: 四档一致 {s}/{len(g)}  正确与否一致 {b}/{len(g)}  codex 正确 {sum(x == '+' for x in g.values())}  裁判正确 {sum(x == '+' for x in v.values())}")
    if tot:
        print(f"校准合计：正确与否一致 {same}/{tot} = {same / tot:.1%}")
    R = {}
    for (rec, name), us in U.items():
        r = {"chars": len(norm("".join(u["text"] for u in us)))}
        for j, lab in ((0, "live"), (1, "bg")):
            ids = [p["id"] for p in P[rec] if p["j"] == j]
            if ids and (rec, name) in V:
                c = [V[rec, name].get(i) for i in ids]
                r[lab] = {"n": len(ids), **{k: c.count(k) for k in "+~x-?"}}
        d = drafts[rec]; ref, ro = flat(d); hyp, ho = flat(us); hit, _ = align(ref, hyp)
        live = [i for i in range(len(ref)) if d[ro[i]]["who"] in ("男声", "女声")]
        r["draft_hit"] = round(sum(hit[i] is not None for i in live) / len(live), 4)
        r["male_hit"], r["female_hit"] = (round(sum(hit[i] is not None for i in z) / len(z), 4) for z in ([i for i in live if d[ro[i]]["who"] == w] for w in ("男声", "女声")))
        if len(us) > 1 and any(u.get("speaker") for u in us):
            sp = [(d[ro[i]]["who"], us[ho[hit[i]]]["speaker"]) for i in live if hit[i] is not None]
            r["spk"] = round(sum((w == "男声" and s in ("佩戴者", "wearer")) or (w == "女声" and s.startswith(("对话者", "partner"))) for w, s in sp) / len(sp), 4)
            bg = [us[ho[h]]["speaker"] for i, h in enumerate(hit) if h is not None and d[ro[i]]["who"] == "背景声"]
            if len(bg) > 20:
                r["bg_as_live"] = round(sum("背景" not in s for s in bg) / len(bg), 4)
            dt, firstr, firsth = [], {}, {}
            for i, k in enumerate(ro): firstr.setdefault(k, i)
            for i, k in enumerate(ho): firsth.setdefault(k, i)
            for k, i in firstr.items():
                h = next((hit[x] - (x - i) for x in range(i, min(i + 3, len(ref))) if hit[x] is not None and ro[x] == k), None)
                if h is not None and 0 <= h < len(ho) and abs(firsth[ho[h]] - h) <= 1:
                    dt.append(abs(float(us[ho[h]]["start"]) - d[k]["t"] - 0.5))
            if len(dt) >= 8:
                r["dt"] = {"n": len(dt), "median": round(statistics.median(dt), 1), "over5": round(sum(x > 5 for x in dt) / len(dt), 3), "max": round(max(dt), 1)}
        endt = C["recs"][rec].get("live_end", 1e9)
        used = {h for h in hit if h is not None}
        lasth = max((hit[i] for i in range(len(ref)) if hit[i] is not None and d[ro[i]]["t"] < endt), default=0)
        r["extra_live"] = sum(1 for h in range(lasth + 1) if h not in used and "背景" not in str(us[ho[h]].get("speaker")))
        if rec == "07" and C.get("clean"):
            r["clean_err"] = sum(fit_cer(norm(c), hyp) for c in C["clean"])
        R.setdefault(name, {})[rec] = r
    (out / f"eval_result{a.tag}.json").write_text(json.dumps({"judge": a.judge, "result": R, "verdicts": {f"{k[0]}|{k[1]}": v for k, v in V.items()},
        "points": {k: [{x: p[x] for x in ("id", "t", "q", "j")} for p in v] for k, v in P.items()}}, ensure_ascii=False, indent=1), encoding="utf-8")
    for rec in C["recs"]:
        print(f"\n== {rec} ==")
        for name, z in R.items():
            if rec in z:
                r = z[rec]; f = lambda q: "" if q not in r else f"{r[q]['+']}/{r[q]['n']} (~{r[q]['~']} x{r[q]['x']} -{r[q]['-']} ?{r[q]['?']})"
                print(f"{name:22s} 现场 {f('live'):28s} 背景 {f('bg'):28s} 命中 {r['draft_hit']:.3f} 男{r['male_hit']:.2f} 女{r['female_hit']:.2f} 说话人 {r.get('spk')} 背景混入 {r.get('bg_as_live')} 时间 {r.get('dt')} 多写 {r['extra_live']} 清晰 {r.get('clean_err')} 字数 {r['chars']}")


if __name__ == "__main__":
    main()