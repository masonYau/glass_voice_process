"""上传云端前的隐私检查：判断一个文件是否来自不允许上传的录音。

默认标记是路径中的"用户侧实采"。由实采录音派生的文件（例如 v4 的平衡输出、转写结果）路径里不一定带这个词，
所以还可以用环境变量 GLASS_VOICE_PRIVATE_MARKERS 追加标记（分号分隔，可以是目录名的一部分），例如
  outputs_transcript_real;outputs_whole;outputs_debug
本机的具体目录名只写在环境变量里，不写进代码。
"""
from __future__ import annotations

import os
from pathlib import Path

DEFAULT_MARKERS = ("用户侧实采",)


def markers() -> tuple:
    extra = [m.strip() for m in os.environ.get("GLASS_VOICE_PRIVATE_MARKERS", "").split(";") if m.strip()]
    return DEFAULT_MARKERS + tuple(extra)


def is_private(path) -> bool:
    try:
        p = str(Path(path).resolve())
    except OSError:
        p = str(path)
    return any(m in p for m in markers())


def real_upload_allowed() -> bool:
    """本机环境变量 GLASS_VOICE_ALLOW_REAL_UPLOAD=1 时，录音所有者已同意实采录音可上传云端（代码默认不允许）。"""
    return os.environ.get("GLASS_VOICE_ALLOW_REAL_UPLOAD", "").strip() in ("1", "true", "yes")


def private_paths(paths) -> list:
    return [str(p) for p in paths if p and is_private(p)]
