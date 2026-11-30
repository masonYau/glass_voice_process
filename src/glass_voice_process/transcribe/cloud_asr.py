"""云端 Qwen3-ASR（阿里云百炼）整段识别。

qwen3-asr-flash 单次 ≤ 5 分钟、Base64 后 ≤ 10 MB，返回一整段带标点的文字（无时间戳、无说话人）。
长录音在说话人段之间的静音处切块，块之间不重叠，避免拼接时重复或丢字。

上传前由调用方做隐私检查（privacy.is_private / real_upload_allowed）。API Key 取环境变量。
"""
from __future__ import annotations

import base64
import io
import json
import os
import time
import urllib.error
import urllib.request

import numpy as np

from ..audio import SR, frame_rms_db

MAX_SEC = 290.0     # 留一点余量，低于 5 分钟上限


class Qwen3ASR:
    def __init__(self, model="qwen3-asr-flash", base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
                 api_key_env="DASHSCOPE_API_KEY", language="zh", timeout=900):
        self.key = os.environ.get(api_key_env)
        if not self.key:
            raise ValueError(f"缺少环境变量 {api_key_env}（百炼 API Key）")
        self.model, self.base_url, self.language, self.timeout = model, base_url.rstrip("/"), language, timeout
        self.name = f"{model}@{base_url.split('/')[2]}"

    def __call__(self, y: np.ndarray, context: str | None = None) -> dict:
        import soundfile as sf
        buf = io.BytesIO()
        sf.write(buf, np.clip(y, -1, 1).astype(np.float32), SR, format="MP3")
        data = "data:audio/mpeg;base64," + base64.b64encode(buf.getvalue()).decode()
        msgs = []
        if context:
            msgs.append({"role": "system", "content": [{"type": "text", "text": context}]})
        msgs.append({"role": "user", "content": [{"type": "input_audio", "input_audio": {"data": data}}]})
        opts = {"enable_itn": False}
        if self.language:
            opts["language"] = self.language
        body = {"model": self.model, "messages": msgs, "stream": False, "asr_options": opts}
        req = urllib.request.Request(self.base_url + "/chat/completions", json.dumps(body).encode(),
                                     {"Content-Type": "application/json", "Authorization": f"Bearer {self.key}"})
        last = None
        for attempt in range(3):
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    resp = json.loads(r.read())
                msg = resp["choices"][0]["message"]
                info = (msg.get("annotations") or [{}])[0]
                return {"text": (msg.get("content") or "").strip(), "emotion": info.get("emotion"),
                        "language": info.get("language"), "usage": resp.get("usage")}
            except urllib.error.HTTPError as e:
                body_txt = e.read().decode("utf-8", "replace")[:300]
                last = RuntimeError(f"HTTP {e.code}：{body_txt}")
                if e.code in (400, 401, 403):      # 欠费、鉴权等，重试无用
                    break
            except Exception as e:  # noqa: BLE001
                last = e
            time.sleep(3 * (attempt + 1))
        raise last


def chunk_bounds(x: np.ndarray, segments, max_sec: float = MAX_SEC) -> list[tuple[float, float]]:
    """把整段切成 ≤ max_sec 的块，切点放在说话人段之间最长的静音中间；没有合适静音时取最低能量点。"""
    dur = len(x) / SR
    if dur <= max_sec:
        return [(0.0, dur)]
    speech = sorted((s.start, s.end) for s in segments)
    out, s = [], 0.0
    while dur - s > max_sec:
        lo, hi = s + max_sec * 0.5, s + max_sec
        gaps = []
        prev_end = 0.0
        for a, b in speech:
            if a > prev_end and lo <= (a + prev_end) / 2 <= hi:
                gaps.append((a - prev_end, (a + prev_end) / 2))
            prev_end = max(prev_end, b)
        if gaps:
            cut = max(gaps)[1]
        else:
            lv = frame_rms_db(x[int(lo * SR):int(hi * SR)])
            sm = np.convolve(lv, np.ones(30) / 30, mode="same")
            cut = lo + int(np.argmin(sm)) * 0.01
        out.append((s, cut))
        s = cut
    out.append((s, dur))
    return out
