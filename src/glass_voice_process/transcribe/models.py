"""转写流程用到的模型（目录型，放在模型目录下的子目录里）。

与说话人分离的模型共用同一个模型目录（GLASS_VOICE_MODELS），每个模型一个子目录：

  sherpa-onnx-paraformer-zh-2024-03-09/{model.int8.onnx, tokens.txt}         第 2 步主识别
  sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17/{model.int8.onnx, tokens.txt}  第 2 步交叉校验 + 第 3 步情绪/事件
  sherpa-onnx-punct-ct-transformer-zh-en-vocab272727-2024-04-12/model.onnx    标点（可选；缺省时从 SenseVoice 对齐标点）
  sherpa-onnx-ced-mini-audio-tagging-2024-04-19/{model.int8.onnx, class_labels_indices.csv}  第 4 步场景
"""
from __future__ import annotations

import shutil
import tarfile
import tempfile
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

from ..models import model_dir

_HF = "https://huggingface.co/csukuangfj"
_GH = "https://github.com/k2-fsa/sherpa-onnx/releases/download"


@dataclass(frozen=True)
class DirModel:
    subdir: str
    files: tuple                      # 必需的文件
    license: str
    note: str
    urls: dict = field(default_factory=dict)   # 逐个文件下载 {文件名: url}
    archive: str | None = None        # 或者整包下载（tar.bz2），解压后取 files


ASR_MODELS = {
    "paraformer_zh": DirModel(
        "sherpa-onnx-paraformer-zh-2024-03-09", ("model.int8.onnx", "tokens.txt"), "Apache-2.0（FunASR 模型许可）",
        "Paraformer-large 中文识别（int8，约 227 MB）",
        urls={f: f"{_HF}/sherpa-onnx-paraformer-zh-2024-03-09/resolve/main/{f}" for f in ("model.int8.onnx", "tokens.txt")}),
    "sensevoice": DirModel(
        "sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17", ("model.int8.onnx", "tokens.txt"), "FunASR 模型许可",
        "SenseVoice-Small（int8，约 239 MB）：交叉校验识别、情绪、声学事件",
        urls={f: f"{_HF}/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17/resolve/main/{f}"
              for f in ("model.int8.onnx", "tokens.txt")}),
    "punct": DirModel(
        "sherpa-onnx-punct-ct-transformer-zh-en-vocab272727-2024-04-12", ("model.onnx",), "Apache-2.0",
        "CT-Transformer 中英标点（可选，约 280 MB 压缩包）",
        archive=f"{_GH}/punctuation-models/sherpa-onnx-punct-ct-transformer-zh-en-vocab272727-2024-04-12.tar.bz2"),
    "ced": DirModel(
        "sherpa-onnx-ced-mini-audio-tagging-2024-04-19", ("model.int8.onnx", "class_labels_indices.csv"), "Apache-2.0",
        "CED-mini AudioSet 527 类声音标签（约 47 MB 压缩包）：场景",
        archive=f"{_GH}/audio-tagging-models/sherpa-onnx-ced-mini-audio-tagging-2024-04-19.tar.bz2"),
    "gtcrn": DirModel(
        "speech_enhancement", ("gtcrn_simple.onnx",), "MIT", "GTCRN 语音增强（约 0.5 MB，--asr-input gtcrn）",
        urls={"gtcrn_simple.onnx": f"{_GH}/speech-enhancement-models/gtcrn_simple.onnx"}),
    "dpdfnet": DirModel(
        "speech_enhancement", ("dpdfnet2.onnx",), "见 sherpa-onnx 发布页", "DPDFNet-2 语音增强（约 10 MB，--asr-input dpdfnet）",
        urls={"dpdfnet2.onnx": f"{_GH}/speech-enhancement-models/dpdfnet2.onnx"}),
}

DEFAULT = ("paraformer_zh", "sensevoice", "ced")


def path(name: str, directory=None, required: bool = True) -> Path | None:
    m = ASR_MODELS[name]
    d = model_dir(directory) / m.subdir
    if all((d / f).exists() for f in m.files):
        return d
    if required:
        from ..models import ModelNotFound
        raise ModelNotFound(f"缺少模型 {name}（{m.note}）：{d}\n"
                            f"  下载：glass-voice download-models --only {name}\n"
                            f"  或手动把 {', '.join(m.files)} 放进上面的目录。")
    return None


def download(names=None, directory=None, overwrite=False, log=print) -> dict:
    out = {}
    root = model_dir(directory)
    for name in names or DEFAULT:
        m = ASR_MODELS[name]
        d = root / m.subdir
        if not overwrite and path(name, directory, required=False):
            log(f"[models] 已存在 {d}")
            out[name] = d
            continue
        d.mkdir(parents=True, exist_ok=True)
        if m.urls:
            for f, u in m.urls.items():
                if (d / f).exists() and not overwrite:
                    continue
                log(f"[models] 下载 {name}/{f}：{u}")
                tmp = d / (f + ".part")
                urllib.request.urlretrieve(u, tmp)
                tmp.replace(d / f)
        else:
            log(f"[models] 下载 {name}：{m.archive}")
            with tempfile.TemporaryDirectory() as t:
                tf_path = Path(t) / "a.tar.bz2"
                urllib.request.urlretrieve(m.archive, tf_path)
                with tarfile.open(tf_path) as tf:
                    for mem in tf.getmembers():
                        base = Path(mem.name).name
                        if mem.isfile() and base in m.files:
                            with tf.extractfile(mem) as src, open(d / base, "wb") as dst:
                                shutil.copyfileobj(src, dst)
        log(f"[models] 已保存 {d}（许可 {m.license}）")
        out[name] = d
    return out
