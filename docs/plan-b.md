# 方案 B（F5）· 国产模型高质量融合转写

适用于希望保留现场对白、弱声及背景对白，并且可以使用云端服务的录音。输入原始文件即可，现有的本地 `process` 和 `transcribe` 命令照常使用。

## 数据流与授权

1. 本地读取原声，统一为 16 kHz 单声道。运行 v3 音量均衡，或读取已有 v3 WAV 和分段表。
2. 每块默认最长 35 秒。在窗口后 45% 里优先从最长停顿的中间切开。两路音频的起止点相同。
3. 原声、调音各发给千问 ASR 和豆包一次，共四路。千问保留方言，按词时间、停顿和标点合并成句。各路候选共用块内时间轴。
4. 豆包再接收原声、调音、四路候选和 v3 分段信息，复听定稿。保留佩戴者、对话者、背景声标签。把块内时间转换为整条录音的时间，再按开始时间排序。
5. 程序用 `verify` 核对 Markdown 原话与 JSON 定稿。说话人、时间、语义准确性和漏句仍需回听。

每块通常有 **2 次百炼请求、3 次火山方舟请求**，其中复核请求包含两段音频。重试会增加请求数。录音按块顺序处理，每块内部默认并发 4 路。不使用 DeepSeek，不需要本地 Paraformer 或 SenseVoice 权重。

必须选 `--allow-cloud` 或 `--cache-only`。前者允许上传音频、向方舟提交候选文字和分段信息，可能产生费用。项目默认拦截路径含“用户侧实采”的文件，`GLASS_VOICE_PRIVATE_MARKERS` 可追加标记，以分号分隔。只有取得录音所有者明确同意后，才可额外指定 `--allow-real-upload` 或使用本项目已有的本机授权环境变量 `GLASS_VOICE_ALLOW_REAL_UPLOAD=1`。路径规则无法自动判断录音是否有授权。

## 从原声生成对话稿

在仓库根目录安装项目，Python 需要 3.10 或以上。MP3 编码要求 soundfile 所用的 libsndfile 支持 MPEG。

```bash
pip install -e .
glass-voice download-models --only silero_vad campplus
```

在运行进程的环境中配置 `DASHSCOPE_API_KEY` 和 `ARK_API_KEY`，不要把密钥写入代码或命令参数。下面示例的录音需已获云端处理授权。

```bash
glass-voice transcribe-b input.wav -o outputs_plan_b --allow-cloud
glass-voice verify outputs_plan_b/input_transcript.md outputs_plan_b/input_transcript.json
```

也可以用 `python -m glass_voice_process` 替代 `glass-voice`。可传多个原始文件或一个录音目录。目录只读取当前层，同批文件不能同名。请把原声与生成的分轨放在不同目录，避免将分轨也当作新输入。

已有 v3 时可复用其结果。下面两步可以分开执行，第二步的输入仍是原声。

```bash
glass-voice process input.wav -m v3 -o outputs_v3 --no-tracks
glass-voice transcribe-b input.wav --tracks-dir outputs_v3 -o outputs_plan_b --allow-cloud
```

`--tracks-dir` 需要 `input_balanced.wav` 和 `input_segments.csv`。如果有 `input_result.json`，程序也会检查方法名。请确保调音与原声来自同一录音，程序会检查长度，无法仅凭长度确认录音身份。

## 离线复现与续跑

```bash
glass-voice transcribe-b input.wav --tracks-dir outputs_v3 --cache-only --cache-dir outputs_frameworks/cache -o outputs_replay
```

此模式无需密钥，不请求云服务，缓存未命中就退出。复用 `tools/framework_bench.py` 的 F5 响应时，请使用当时的原始文件、v3 目录、模型名和切块参数。缓存键由服务地址和请求体计算，音频编码器版本、分段、提示词或模型改变都可能使缓存失效。

在线执行时先读缓存，只对缺失的请求联网。成功解析的响应按请求写入缓存，默认位于输出目录下的 `.plan-b-cache`。任一路失败即停止，不用缺少候选的结果代替 F5。解决问题后以相同配置重跑即可复用已有响应。遇到损坏缓存时，先移出提示的单个缓存文件。重复运行会覆盖同名成稿，建议保留独立的人工校对副本。

千问明确返回 HTTP 400、`CLIENT_ERROR` 且消息为 `ASR_RESPONSE_HAVE_NO_WORDS` 时，该路按空候选缓存。它只表示该模型未识别出词，豆包仍会复听两轨。其他 HTTP 400 仍按失败处理。

输出、缓存和录音可能含有真实姓名、号码等个人信息。请限制访问，尤其不要提交自定义缓存目录。日志不打印请求体或密钥。

## 结果与参数

| 文件 | 内容 |
|---|---|
| `*_transcript.md` | 整条录音时间、说话人、定稿文字和用于校验的句子 ID |
| `*_transcript.json` | `utterances[].asr.text` 为最终文字，`start/end` 为整条录音的秒数，`asr.chunk` 指向块编号 |
| `*_verify.json` | Markdown 与 JSON 的一致性检查，用于发现漏行、错序和意外改字 |

`meta.chunks` 保存各块的开始和结束秒数、四路原始候选及裁决句数。候选时间相对各块起点，模型可能报出偏移时间。最终句子按块边界限制时间。没有逐字强制对齐或独立声纹身份验证。耗时、实际 HTTP 请求和缓存命中分别在 `meta.seconds`、`meta.http_requests`、`meta.cache_hits`。

| 参数 | 默认 | 含义 |
|---|---|---|
| `--ark-model` | `doubao-seed-2-1-lite-260915` | 识别与复听共用的方舟模型或接入点 |
| `--asr-model` | `qwen-audio-3.1-asr-flash` | 百炼 ASR 模型，需支持词级时间和方言保留 |
| `--chunk` | 35 | 每块最长秒数，至少 1 秒 |
| `--workers` | 4 | 块内并发 1～4，服务限流时可降至 1 |
| `--timeout` | 240 | 单次请求超时秒数 |
| `--retries` | 2 | 网络错误和部分 408、429、5xx 的额外重试次数，范围 0～5 |
| `--model-dir` | 项目默认路径 | 现场运行 v3 时读取本地模型 |

默认模型名对应历史实验。在线运行需要账号已开通相应模型和权限。

## Python API

```python
from glass_voice_process.plan_b import PlanBConfig, transcribe_b

result = transcribe_b(
    "input.wav",
    tracks_dir="outputs_v3",
    cache_dir="outputs_frameworks/cache",
    cache_only=True,
    config=PlanBConfig(chunk=35, workers=4),
)
files = result.save("outputs_replay")
print(files["markdown"], result.check["ok"])
```

在线运行时，在确认有授权后将 `cache_only=True` 替换为 `allow_cloud=True`。省略 `tracks_dir` 即自动生成 v3。

## 回归验证

`python -m pytest -q tests/test_plan_b.py` 使用合成录音和模拟响应，不发网络请求。另在开发机上分别以现有 v3 和自动 v3 两种方式回放历史 07、06 的 22 个块。两种入口均命中 110 次缓存，67 句和 76 句的原话、时间和说话人均与原 F5 一致。真实录音及缓存不随仓库发布。
