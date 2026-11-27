"""调试入口：把转写流程的六步拆开逐步运行，每步打印耗时和要点，方便在 IDE 里打断点、查看中间结果。

用法
  python debug_transcribe.py 录音.wav                         # 跑完六步，输出到 outputs_debug/
  python debug_transcribe.py 录音.wav --until 2               # 只跑到第 2 步（转写）
  python debug_transcribe.py 录音.wav --tracks-dir outputs    # 复用 glass-voice process 的 v4 输出，跳过分离
  python debug_transcribe.py 录音.wav --utt u012              # 额外打印某一句的全部中间结果
  python debug_transcribe.py 录音.wav --composer openai --llm-model qwen2.5:3b
  python debug_transcribe.py                                  # 不给参数时读取 debug_local.json（见下）

本机默认值可写在同目录的 debug_local.json（已在 .gitignore 中，不会提交），例如：
  {"input": "D:/.../input-01.wav", "out": "D:/.../outputs_debug", "model_dir": "D:/.../glass_voice_models"}

IDE 调试：在 main() 里任意一步之后打断点，变量 utts / tracks / scenes / roles / tx 就是该步的结果。
注意：--show-text 会把识别出的原话打印到终端，实采录音请只在本机查看。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "src"))            # 未 pip install 时也能直接运行


def _load_local():
    p = HERE / "debug_local.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def _args():
    loc = _load_local()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", nargs="?", default=loc.get("input"), help="混合录音")
    ap.add_argument("-o", "--out", default=loc.get("out", "outputs_debug"))
    ap.add_argument("--tracks-dir", default=loc.get("tracks_dir"), help="已有 v4 输出目录（含 *_segments.csv 与分轨）")
    ap.add_argument("--model-dir", default=loc.get("model_dir"))
    ap.add_argument("-m", "--method", default=loc.get("method", "v4"))
    ap.add_argument("--num-partners", type=int, default=loc.get("num_partners"))
    ap.add_argument("--until", type=int, default=6, choices=range(1, 7), help="跑到第几步为止")
    ap.add_argument("--composer", default=loc.get("composer", "rules"), choices=["rules", "openai", "transformers", "omni"])
    ap.add_argument("--llm-url", default=loc.get("llm_url", "http://127.0.0.1:11434/v1"))
    ap.add_argument("--llm-model", default=loc.get("llm_model"))
    ap.add_argument("--emotion", default=loc.get("emotion", "auto"), choices=["auto", "sensevoice", "emotion2vec"])
    ap.add_argument("--asr-input", default=loc.get("asr_input", "best"),
                    help="送进识别的音频：track/mix/light/gtcrn/dpdfnet 或逗号组合，预设 best / enhance")
    ap.add_argument("--no-scene", action="store_true")
    ap.add_argument("--no-pitch", action="store_true", help="不算音高（pyin 较慢）")
    ap.add_argument("--utt", action="append", default=[], help="打印这些句子的全部中间结果，可重复")
    ap.add_argument("--show-text", action="store_true", help="打印每句识别出的原话（默认只打印统计）")
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    if not a.input:
        ap.error("请给出输入录音，或在 debug_local.json 里写 input")
    return a


class Step:
    def __init__(self, n, title):
        self.n, self.title = n, title

    def __enter__(self):
        print(f"\n=== 第 {self.n} 步：{self.title}")
        self.t = time.time()
        return self

    def __exit__(self, *exc):
        print(f"--- 第 {self.n} 步用时 {time.time() - self.t:.1f} s")


def _show(u, show_text):
    d = u.to_dict()
    if not show_text:
        a = dict(d["asr"])
        for k in ("text", "raw", "units", "sensevoice", "sensevoice_itn"):
            if k in a:
                a[k] = f"<{len(a[k])} 项/字符，未显示>"
        a["uncertain"] = [{"unit_start": x["unit_start"], "unit_end": x["unit_end"]} for x in a.get("uncertain", [])]
        d["asr"] = a
    print(json.dumps(d, ensure_ascii=False, indent=1, default=float))


def main():
    a = _args()
    if a.model_dir:
        os.environ["GLASS_VOICE_MODELS"] = a.model_dir
    from glass_voice_process.audio import load_audio
    from glass_voice_process.transcribe import compose, labels, load_v4_outputs, timeline
    from glass_voice_process.transcribe.verify import verify

    src = Path(a.input)
    name = src.stem
    x = load_audio(src)
    print(f"输入 {src}（{len(x) / 16000:.1f} s），模型目录 {os.environ.get('GLASS_VOICE_MODELS', '默认')}")

    # ---------------- 1 对齐与分段
    with Step(1, "对齐与分段"):
        if a.tracks_dir:
            segments, tracks = load_v4_outputs(a.tracks_dir, name)
            print(f"读取 {a.tracks_dir} 中的分段与分轨")
        else:
            from glass_voice_process.pipeline import Pipeline
            kw = {"num_partners": a.num_partners} if a.num_partners else {}
            r = Pipeline(method=a.method, model_dir=a.model_dir, **kw)(x, 16000)
            segments, tracks = r.segments, r.tracks
            r.save(Path(a.out) / "separation", name)      # 保存分轨，之后可用 --tracks-dir 跳过分离
        utts = timeline.build(segments, tracks)
        for sp in sorted(tracks):
            us = [u for u in utts if u.speaker == sp]
            print(f"  {sp:10s} {len(us):3d} 句 {sum(u.dur for u in us):6.1f} s")
        print(f"  共 {len(utts)} 句，重叠 {sum(u.overlap for u in utts)} 句")
    if a.until == 1:
        return

    # ---------------- 2 逐句转写
    with Step(2, "逐句转写（Paraformer + SenseVoice）"):
        from glass_voice_process.transcribe.asr import ASR
        asr = ASR(a.model_dir, num_threads=a.threads)
        print(f"  标点来源：{asr.punct_source}")
        from glass_voice_process.transcribe import _Enhancer, _Inputs, _pick_input, parse_asr_input
        modes = parse_asr_input(a.asr_input)
        print(f"  识别输入：{a.asr_input} → {modes}")
        enh = {k: _Enhancer(k, a.model_dir, a.threads) for k in modes if k in _Enhancer.FILES}
        make_inputs = _Inputs(x, tracks, modes, a.model_dir, True, enh)
        clips = {}
        for u in utts:
            cands = make_inputs(u)
            res = {k: asr(y, max(0.0, u.start - 0.12)) for k, y in cands.items()}
            pick = _pick_input(res)
            clips[u.id], u.asr = cands[pick], res[pick]
            u.asr["input"] = pick
            if len(res) > 1:
                u.asr["input_candidates"] = {k: {"agreement": r.get("agreement"), "units": len(r.get("units", [])),
                                                 "uncertain": len(r.get("uncertain", []))} for k, r in res.items()}
            line = f"  {u.id} {u.speaker:10s} {u.start:7.2f}-{u.end:7.2f} 一致率 {u.asr.get('agreement', 0):.2f} " \
                   f"不确定 {len(u.asr.get('uncertain', []))} 处 输入 {u.asr.get('input')}"
            if a.show_text:
                line += f"  {u.asr['text']}"
            print(line)
        live = [u for u in utts if not u.asr.get("empty")]
        print(f"  非空 {len(live)} 句，空 {len(utts) - len(live)} 句")
    if a.until == 2:
        return

    # ---------------- 3 每句标签
    with Step(3, "情绪 / 韵律 / 事件"):
        e2v = None
        if a.emotion in ("auto", "emotion2vec"):
            try:
                e2v = labels.Emotion2Vec(model_dir=a.model_dir)
            except Exception as e:  # noqa: BLE001
                if a.emotion == "emotion2vec":
                    raise
                print(f"  未启用 emotion2vec（{type(e).__name__}: {e}），用 SenseVoice 情绪")
        for u in live:
            s0, s1 = int(u.start * 16000), int(u.end * 16000)
            u.labels["prosody"] = labels.prosody(tracks[u.speaker][s0:s1], u.start, len(u.asr["units"]),
                                                 u.asr.get("unit_times"), pitch=not a.no_pitch)
            labels.emotion_and_events(u, e2v, clips[u.id])
        stats = labels.speaker_stats(utts)
        labels.describe(utts, stats)
        print("  说话人基线：", json.dumps(stats, ensure_ascii=False, default=float))
        for u in live:
            emo = u.labels.get("emotion", {})
            ds = "，".join(d["text"] for d in u.labels.get("descriptors", []))
            print(f"  {u.id} 情绪 {emo.get('label')}({emo.get('conf')}) 事件 {[e['label'] for e in u.labels['events']]} {ds}")
    if a.until == 3:
        return

    # ---------------- 4 场景
    with Step(4, "场景与角色"):
        from glass_voice_process.transcribe.scene import SceneTagger, speaker_roles
        scenes = [] if a.no_scene else SceneTagger(a.model_dir, num_threads=a.threads)(x)
        for w in scenes:
            print(f"  {w['start']:6.1f}-{w['end']:6.1f} {w['scene']}({w['conf']}) 依据 {w['evidence']}  前 3 标签 {w['top_tags'][:3]}")
        roles = speaker_roles(utts)
        print("  角色：", json.dumps(roles, ensure_ascii=False))
    if a.until == 4:
        return

    # ---------------- 5 组稿
    with Step(5, f"组稿（{a.composer}）"):
        kw = {}
        if a.composer == "openai":
            kw = {"base_url": a.llm_url, "model": a.llm_model or "qwen2.5:3b"}
        elif a.composer in ("transformers", "omni"):
            kw = {"model_path": a.llm_model}
        llm = compose.make_composer(a.composer, **kw)
        audio_for = (lambda part: [(u.id, clips[u.id]) for u in part][:6]) if a.composer == "omni" else None
        info = compose.compose(utts, roles, scenes, llm, audio_for=audio_for)
        print(f"  作者 {info['composer']}，被退回规则的句子 {len(info['rejected'])} 句")
        for r_ in info["rejected"][:10]:
            print("   ", r_["id"], r_["reason"])
        md = compose.render(name, utts, roles, scenes, info, asr_info=f"，标点：{asr.punct_source}")
    if a.until == 5:
        return

    # ---------------- 6 校验 + 保存
    with Step(6, "原话校验"):
        from glass_voice_process.transcribe import Transcript
        tx = Transcript(name, utts, roles, scenes, info, md, verify(md, utts),
                        {"composer": info["composer"], "punct": asr.punct_source, "debug": True})
        files = tx.save(a.out, name)             # 写盘后从磁盘读回再校验一次
        c = tx.check
        print(f"  {'通过' if c['ok'] else '失败'}：{c['utterances']} 句，{c['checked_words']} 字/词，不确定 {c['uncertain_marks']} 处")
        for e in c["errors"][:20]:
            print("   ", e if a.show_text else {k: v for k, v in e.items() if k in ("id", "error")})
        print(f"  已写出 {files['markdown']}")

    for uid in a.utt:
        u = next((u for u in utts if u.id == uid), None)
        print(f"\n=== {uid}" + ("" if u else "：不存在"))
        if u:
            _show(u, a.show_text)


if __name__ == "__main__":
    main()
