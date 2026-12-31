"""方案 B 的请求缓存和传输。只把解析成功的响应写入缓存。"""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from threading import Lock

ARK = "https://ark.cn-beijing.volces.com/api/v3/chat/completions"
DASH = "https://dashscope.aliyuncs.com/api/v1/services/aigc/multimodal-generation/generation"


class PlanBError(RuntimeError):
    """可直接展示的错误，不含密钥、音频、响应正文或候选文字。"""


def atomic_write(path: Path, text: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    f = tempfile.NamedTemporaryFile(dir=path.parent, delete=False, mode="w", encoding="utf-8")
    tmp = Path(f.name)
    try:
        with f:
            f.write(text)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


class Client:
    def __init__(self, cache: Path, *, cache_only: bool, timeout: float, retries: int):
        self.cache = cache
        self.cache_only = cache_only
        self.timeout = timeout
        self.retries = retries
        self.hits = self.requests = 0
        self.lock = Lock()
        self.keys = {}
        if not cache_only:
            for url, name in ((ARK, "ARK_API_KEY"), (DASH, "DASHSCOPE_API_KEY")):
                key = os.environ.get(name, "").strip()
                if not key:
                    raise PlanBError(f"缺少环境变量 {name}")
                self.keys[url] = key

    def call(self, url, body, parse):
        # 保留实验脚本的序列化方式，模型、提示词和 MP3 字节都参与键计算。
        payload = json.dumps(body, ensure_ascii=False).encode()
        key = hashlib.sha256(url.encode() + payload).hexdigest()[:24]
        path = self.cache / (key + ".json")
        if path.is_file():
            try:
                value = parse(json.loads(path.read_text(encoding="utf-8")))
            except (ValueError, KeyError, TypeError, IndexError, AttributeError, OverflowError, PlanBError):
                raise PlanBError(f"无效缓存 {path.name}，请移出后重试") from None
            with self.lock:
                self.hits += 1
            return value
        if self.cache_only:
            raise PlanBError(f"离线缓存未命中 {path.name}，未发起网络请求")
        response = self._send(url, payload)
        try:
            value = parse(response)
        except (ValueError, KeyError, TypeError, IndexError, AttributeError, OverflowError):
            raise PlanBError("服务响应格式异常，未缓存") from None
        atomic_write(path, json.dumps(response, ensure_ascii=False))
        return value

    def _send(self, url, payload):
        req = urllib.request.Request(url, payload, {
            "Content-Type": "application/json", "Authorization": "Bearer " + self.keys[url],
        })
        opener = urllib.request.build_opener(_NoRedirect())
        for attempt in range(self.retries + 1):
            with self.lock:
                self.requests += 1
            try:
                with opener.open(req, timeout=self.timeout) as r:
                    return json.loads(r.read())
            except urllib.error.HTTPError as exc:
                with exc:
                    if url == DASH and exc.code == 400:
                        # 百炼在没有识别出词时也可能返回 400。仅归一化明确的无词响应。
                        try:
                            detail = json.loads(exc.read(4096))
                        except (ValueError, OSError):
                            detail = None
                        if (isinstance(detail, dict) and detail.get("code") == "CLIENT_ERROR"
                                and detail.get("message") == "ASR_RESPONSE_HAVE_NO_WORDS"):
                            return {"output": {"sentence": None, "text": ""},
                                    "reason": "ASR_RESPONSE_HAVE_NO_WORDS"}
                error = f"HTTP {exc.code}"
                if exc.code not in (408, 429, 500, 502, 503, 504):
                    raise PlanBError(error) from None
            except OSError:
                error = "网络连接失败或超时"
            except ValueError:
                raise PlanBError("服务没有返回 JSON") from None
            if attempt == self.retries:
                raise PlanBError(error) from None
            time.sleep(min(2 ** attempt, 8))
