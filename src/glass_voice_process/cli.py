"""命令行：
  glass-voice process <输入文件或目录...> -o <输出目录> [--method v3|v4|v5] [参数]
  glass-voice download-models [--only silero_vad pyannote_segmentation campplus mossformer2] [--dir 目录]
  glass-voice models            查看模型目录与状态
  glass-voice transcribe <输入...> -o <输出目录> [--tracks-dir v4输出目录] [--composer rules|openai|transformers|omni]
                                对话转写：原话（ASR）+ 场景/情绪/语气舞台说明，并逐字校验
  glass-voice verify <稿.md> <稿.json>   重新校验（例如人工改过稿子之后）
  glass-voice transcribe-b <输入...> -o <输出目录> --allow-cloud   原声和 v3 四路识别，豆包复听
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import fields

from . import models
from .config import METHODS, Config
from .pipeline import Pipeline, iter_inputs, quiet

# 命令行可覆盖的 Config 参数（自动生成 --xxx-yyy 选项）
_SKIP = {"method", "model_dir", "v5_trim"}


def _add_config_args(ap):
    g = ap.add_argument_group("处理参数（不填则用所选方法的默认值，详见 README 参数表）")
    for f in fields(Config):
        if f.name in _SKIP:
            continue
        opt = "--" + f.name.replace("_", "-")
        if f.type in ("bool", bool):
            g.add_argument(opt, dest=f.name, default=None, action=argparse.BooleanOptionalAction)
        elif "int" in str(f.type) and "float" not in str(f.type):
            g.add_argument(opt, dest=f.name, type=int, default=None)
        elif "float" in str(f.type):
            g.add_argument(opt, dest=f.name, type=float, default=None)
        else:
            g.add_argument(opt, dest=f.name, type=str, default=None)


def _cmd_process(a):
    if a.config:
        cfg = Config.load(a.config)
        if a.method:
            cfg.method = a.method
    else:
        cfg = Config.preset(a.method or "v4")
    for f in fields(Config):
        v = getattr(a, f.name, None)
        if f.name not in _SKIP and v is not None:
            setattr(cfg, f.name, v)
    if a.model_dir:
        cfg.model_dir = a.model_dir
    if a.trim:
        cfg.v5_trim = {int(k): float(v) for k, v in (t.split("=") for t in a.trim)}
    pipe = Pipeline(cfg, log=quiet if a.quiet else print)
    files = list(iter_inputs(a.inputs))
    if not files:
        print("没有找到输入音频", file=sys.stderr)
        return 2
    for p in files:
        print(f"== {p}  （{cfg.method}）")
        r = pipe(p)
        out = r.save(a.out, p.stem, plot=a.plot, save_tracks=not a.no_tracks)
        for sp, d in r.summary().items():
            print(f"  {sp:10s} {d['segments']:3d} 段 {d['seconds']:7.1f}s  原始电平 {d['level_db']} dBFS  增益 {d['gain_db']} dB")
        print(f"  已写出 {out['balanced']}")
    if a.save_config:
        cfg.save(a.save_config)
    return 0


def _cmd_download(a):
    from .transcribe import models as tx_models
    only = a.only or ["silero_vad", "pyannote_segmentation", "campplus"]
    sep = [n for n in only if n in models.MODELS]
    tx = [n for n in only if n in tx_models.ASR_MODELS]
    if sep:
        models.download(sep, a.dir, overwrite=a.overwrite)
    if tx:
        tx_models.download(tx, a.dir, overwrite=a.overwrite)
    return 0


def _cmd_transcribe(a):
    from .transcribe import Transcriber
    kw = {}
    if a.asr_mode == "qwen3":
        from .privacy import private_paths, real_upload_allowed
        if not a.allow_cloud:
            print("--asr-mode qwen3 会把整段录音发到阿里云百炼识别，请加 --allow-cloud 确认", file=sys.stderr)
            return 2
        bad = private_paths(list(a.inputs) + [a.tracks_dir])
        if bad and not (a.allow_real_upload or real_upload_allowed()):
            print(f"拒绝：实采录音按项目规定不得上传云端：{bad}（确需上传请加 --allow-real-upload，"
                  "或在本机设环境变量 GLASS_VOICE_ALLOW_REAL_UPLOAD=1）", file=sys.stderr)
            return 2
    if a.composer == "cloud-omni":
        from .privacy import private_paths
        bad = private_paths(list(a.inputs) + [a.tracks_dir])
        if not a.allow_cloud:
            print("--composer cloud-omni 会把音频和文字发到阿里云，请加 --allow-cloud 确认", file=sys.stderr)
            return 2
        from .privacy import real_upload_allowed
        if bad and not (a.allow_real_upload or real_upload_allowed()):
            print(f"拒绝：实采录音按项目规定不得上传云端：{bad}（确需上传请加 --allow-real-upload）", file=sys.stderr)
            return 2
        if bad:
            print(f"注意：按 --allow-real-upload，以下实采录音的音频片段与转写将上传云端：{bad}", file=sys.stderr)
        kw = {"model": a.llm_model or "qwen3.8-omni-flash", "allow_remote": True}
        if a.llm_url != "http://127.0.0.1:11434/v1":
            kw["base_url"] = a.llm_url
    elif a.composer == "openai":
        kw = {"base_url": a.llm_url, "model": a.llm_model}
    elif a.composer in ("transformers", "omni"):
        if not a.llm_model:
            print("--composer transformers/omni 需要 --llm-model 本地模型目录", file=sys.stderr)
            return 2
        kw = {"model_path": a.llm_model}
    sep = {"num_partners": a.num_partners} if a.num_partners else {}
    t = Transcriber(a.model_dir, method=a.method, composer=a.composer, composer_kw=kw, emotion=a.emotion,
                    punct=a.punct, num_threads=a.threads, scene=not a.no_scene, asr_input=a.asr_input, asr_mode=a.asr_mode, cloud_chunk=a.cloud_chunk,
                    qwen3_unit=a.qwen3_unit, qwen3_context=a.qwen3_context,
                    log=quiet if a.quiet else print,
                    **sep)
    files = list(iter_inputs(a.inputs))
    if not files:
        print("没有找到输入音频", file=sys.stderr)
        return 2
    bad = 0
    for p in files:
        print(f"== {p}")
        r = t(p, tracks_dir=a.tracks_dir)
        out = r.save(a.out, p.stem)
        c = r.check
        print(f"  原话校验：{'通过' if c['ok'] else '失败'}（{c['utterances']} 句，{c['checked_words']} 字/词，"
              f"不确定 {c['uncertain_marks']} 处），用时 {r.meta['seconds']} s")
        for e in c["errors"][:10]:
            print("   ", e)
        print(f"  已写出 {out['markdown']}")
        bad += not c["ok"]
    return 1 if bad else 0


def _cmd_verify(a):
    from pathlib import Path
    from .transcribe import verify
    md = Path(a.markdown).read_text(encoding="utf-8")
    data = json.loads(Path(a.json).read_text(encoding="utf-8"))
    c = verify(md, data["utterances"])
    print(json.dumps(c, ensure_ascii=False, indent=1))
    return 0 if c["ok"] else 1


def _cmd_plan_b(a):
    from pathlib import Path

    from .plan_b import PlanBConfig, PlanBError, transcribe_b
    from .privacy import private_paths, real_upload_allowed

    files = list(iter_inputs(a.inputs))
    if not files or any(not p.is_file() for p in files):
        print("请提供存在的录音文件或包含录音的目录", file=sys.stderr)
        return 2
    if len({p.stem.casefold() for p in files}) != len(files):
        print("输入文件同名，无法区分输出，请分开运行", file=sys.stderr)
        return 2
    if not a.cache_only and not a.allow_cloud:
        print("请加 --allow-cloud 允许上传到百炼和火山方舟，或用 --cache-only 离线回放", file=sys.stderr)
        return 2
    if a.allow_cloud and private_paths([*a.inputs, *files, a.tracks_dir]) and not (
            a.allow_real_upload or real_upload_allowed()):
        print("拒绝上传实采录音，仅获录音所有者同意时可加 --allow-real-upload", file=sys.stderr)
        return 2
    try:
        cfg = PlanBConfig(ark_model=a.ark_model, asr_model=a.asr_model, workers=a.workers,
                          chunk=a.chunk, retries=a.retries, timeout=a.timeout)
    except ValueError as exc:
        print(exc, file=sys.stderr)
        return 2
    for p in files:
        try:
            result = transcribe_b(p, config=cfg, tracks_dir=a.tracks_dir, model_dir=a.model_dir,
                                  cache_dir=a.cache_dir or Path(a.out) / ".plan-b-cache",
                                  cache_only=a.cache_only, allow_cloud=a.allow_cloud,
                                  allow_real_upload=a.allow_real_upload, log=quiet if a.quiet else print)
            paths = result.save(a.out)
        except (PlanBError, ValueError, OSError, RuntimeError, KeyError) as exc:
            print(f"{p.name} 处理失败：{exc}", file=sys.stderr)
            return 1
        meta = result.meta
        print(f"{paths['markdown']}  {len(result.utterances)} 句，缓存命中 {meta['cache_hits']} 次，"
              f"HTTP 请求 {meta['http_requests']} 次，耗时 {meta['seconds']} 秒")
        if not result.check["ok"]:
            print(f"文字一致性校验失败，详见 {paths['verify']}", file=sys.stderr)
            return 1
    return 0


def _cmd_models(a):
    d = models.model_dir(a.dir)
    print(f"模型目录：{d}")
    for name, info in models.MODELS.items():
        ok = models.has_model(name, a.dir)
        print(f"  [{'✓' if ok else ' '}] {name:22s} {info.filename:34s} {info.license:11s} {info.note}")
    from .transcribe import models as tx_models
    for name, info in tx_models.ASR_MODELS.items():
        ok = tx_models.path(name, a.dir, required=False) is not None
        print(f"  [{'✓' if ok else ' '}] {name:22s} {info.subdir[:34]:34s} {info.note}")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(prog="glass-voice", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("process", help="处理录音")
    p.add_argument("inputs", nargs="+", help="音频文件或目录")
    p.add_argument("-o", "--out", default="outputs", help="输出目录")
    p.add_argument("-m", "--method", choices=METHODS, default=None, help="v3 / v4（默认）/ v5")
    p.add_argument("--config", help="从 JSON/YAML 读取参数")
    p.add_argument("--save-config", help="把本次使用的参数保存为 JSON/YAML")
    p.add_argument("--model-dir", help="模型目录（默认 GLASS_VOICE_MODELS 或 ~/.cache/glass_voice_process/models）")
    p.add_argument("--plot", action="store_true", help="输出 report.png（需要 matplotlib）")
    p.add_argument("--no-tracks", action="store_true", help="不输出每个说话人的分轨")
    p.add_argument("--trim", action="append", default=[], metavar="ID=DB", help="v5：某轨额外增益，可重复")
    p.add_argument("-q", "--quiet", action="store_true")
    _add_config_args(p)
    p.set_defaults(func=_cmd_process)
    d = sub.add_parser("download-models", help="下载模型")
    from .transcribe.models import ASR_MODELS
    d.add_argument("--only", nargs="+", choices=list(models.MODELS) + list(ASR_MODELS),
                   help="只下载这些（默认：silero_vad pyannote_segmentation campplus；"
                        "转写用 paraformer_zh sensevoice ced，可选 punct）")
    d.add_argument("--dir", help="模型目录")
    d.add_argument("--overwrite", action="store_true")
    d.set_defaults(func=_cmd_download)
    t = sub.add_parser("transcribe", help="对话转写：原话 + 舞台说明 + 逐字校验")
    t.add_argument("inputs", nargs="+", help="混合录音文件或目录")
    t.add_argument("-o", "--out", default="outputs_transcript", help="输出目录")
    t.add_argument("--tracks-dir", help="已有的 glass-voice process 输出目录（含 *_segments.csv 和分轨）；不给则现场跑分离")
    t.add_argument("-m", "--method", choices=METHODS, default="v4", help="现场分离用的方法（默认 v4）")
    t.add_argument("--num-partners", type=int, help="已知对话者人数")
    t.add_argument("--composer", choices=["rules", "openai", "transformers", "omni", "cloud-omni"], default="rules",
                   help="舞台说明作者：rules（默认）/ 本机 OpenAI 兼容接口 / 本地 transformers 文本模型 / Qwen2.5-Omni")
    t.add_argument("--llm-url", default="http://127.0.0.1:11434/v1", help="openai：本机接口地址（只允许 localhost）")
    t.add_argument("--llm-model", help="openai：模型名；transformers/omni：本地模型目录")
    t.add_argument("--emotion", choices=["auto", "sensevoice", "emotion2vec"], default="auto")
    t.add_argument("--punct", choices=["auto", "model", "sensevoice"], default="auto",
                   help="标点来源：auto（有标点模型用模型，否则从 SenseVoice 对齐）")
    t.add_argument("--asr-mode", choices=["local", "qwen3"], default="local",
                   help="local：逐句本地识别（默认）；qwen3：整段送云端 Qwen3-ASR 出原话，fa-zh 本地对齐，本地识别交叉校验")
    t.add_argument("--qwen3-unit", choices=["turn", "chunk"], default="turn",
                   help="qwen3：turn = 按说话人轮次逐段识别（默认，文字天然对齐）；chunk = 整块识别再用 fa-zh 对齐")
    t.add_argument("--qwen3-context", action="store_true",
                   help="qwen3 turn：附上前几句作上下文（默认关：几乎没有语音的片段上模型会照抄上下文）")
    t.add_argument("--cloud-chunk", type=float, default=60.0,
                   help="qwen3：每次送云端的最长秒数（在静音处切；fa-zh 对齐在短块上更准，默认 60）")
    t.add_argument("--allow-cloud", action="store_true",
                   help="允许 cloud-omni 把音频和文字发到阿里云百炼（API Key 取环境变量 DASHSCOPE_API_KEY）")
    t.add_argument("--allow-real-upload", action="store_true",
                   help="cloud-omni：连路径含「用户侧实采」的录音也上传（仅在录音所有者明确同意时使用）")
    t.add_argument("--asr-input", default="best",
                   help="送进识别的音频：track / mix / light / gtcrn / dpdfnet，逗号组合，或预设 best（默认，"
                        "track,mix,light）、enhance（再加两种语音增强）；多种时每句取两模型最一致的")
    t.add_argument("--no-scene", action="store_true", help="不做场景识别")
    t.add_argument("--threads", type=int, default=4)
    t.add_argument("--model-dir")
    t.add_argument("-q", "--quiet", action="store_true")
    t.set_defaults(func=_cmd_transcribe)
    from .plan_b import PlanBConfig
    b = sub.add_parser("transcribe-b", help="方案 B：原声和 v3 分别交给千问、豆包，豆包复听定稿")
    b.add_argument("inputs", nargs="+", help="原始录音文件或目录")
    b.add_argument("-o", "--out", default="outputs_plan_b", help="转录输出目录")
    b.add_argument("--tracks-dir", help="复用 process -m v3 的输出目录，默认现场跑 v3")
    b.add_argument("--model-dir", help="现场跑 v3 时的本地模型目录")
    b.add_argument("--cache-dir", help="响应缓存目录，默认输出目录下 .plan-b-cache")
    mode = b.add_mutually_exclusive_group()
    mode.add_argument("--cache-only", action="store_true", help="仅读取已有缓存，缺失即报错，绝不联网")
    mode.add_argument("--allow-cloud", action="store_true", help="允许向百炼和火山方舟上传音频及向方舟提交候选文字")
    b.add_argument("--allow-real-upload", action="store_true", help="另行允许上传已获同意的实采录音")
    b.add_argument("--ark-model", default=PlanBConfig.ark_model, help="方舟豆包模型或接入点")
    b.add_argument("--asr-model", default=PlanBConfig.asr_model, help="百炼千问 ASR 模型")
    b.add_argument("--chunk", type=float, default=PlanBConfig.chunk, help="最长块秒数，默认 35")
    b.add_argument("--workers", type=int, default=PlanBConfig.workers, help="块内并发数，1 到 4")
    b.add_argument("--timeout", type=float, default=PlanBConfig.timeout, help="请求超时秒数")
    b.add_argument("--retries", type=int, default=PlanBConfig.retries, help="瞬时错误重试次数，0 到 5")
    b.add_argument("-q", "--quiet", action="store_true")
    b.set_defaults(func=_cmd_plan_b)
    v = sub.add_parser("verify", help="重新校验转写稿的原话")
    v.add_argument("markdown")
    v.add_argument("json")
    v.set_defaults(func=_cmd_verify)
    m = sub.add_parser("models", help="查看模型状态")
    m.add_argument("--dir")
    m.set_defaults(func=_cmd_models)
    a = ap.parse_args(argv)
    return a.func(a)


if __name__ == "__main__":
    sys.exit(main())
