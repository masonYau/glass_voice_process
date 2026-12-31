# 更新记录

## 0.2.0（未发布）

- 增加 `glass-voice transcribe-b` 及 `glass_voice_process.plan_b.transcribe_b`。将 F5 原声 / v3 四路识别、豆包复听和文字校验接入正式命令，支持云端授权、离线缓存回放及失败续跑。见 [方案 B](docs/plan-b.md)。

- 新增 `glass_voice_process.transcribe` 与命令 `glass-voice transcribe | verify`：六步对话转写（对齐分段 → Paraformer-zh 转写 + SenseVoice 交叉校验 → 情绪/韵律/事件 → 场景与角色 → 舞台说明组稿 → 原话逐字校验）。原话只来自 ASR，舞台说明作者可选规则 / 本机大模型 / Qwen2.5-Omni。
- `download-models` 增加 `paraformer_zh`、`sensevoice`、`punct`、`ced`。

## 0.1.0（2026-11-25）

首个工程化版本：把实验脚本整理成可调用的 Python 包 `glass_voice_process`。

- 统一入口：`process()` / `Pipeline` / `Config`（可存取 JSON/YAML）/ `Result.save()`；命令行 `glass-voice process | download-models | models`。
- 三种方法：
  - **v3**：降噪 + 双路 Silero（滞回）+ 瞬态剔除 + 电平/直混比判佩戴者 + CAM++ 两步聚类 + 段内电平切分 + 增益流程（缺口桥接、慢释放、底噪约束、瞬态上限、尖峰压制、限幅）。
  - **v4（默认）**：v3 的语音检测改为 pyannote segmentation-3.0（本地 ONNX），按其换人点切分、标记重叠。
  - **v5**：移植 Codex 方法（sherpa-onnx 说话人分离 + 每人固定增益 + MossFormer2 重叠分离）。
- 核心依赖去掉 torch：Silero VAD、CAM++ 改用 onnxruntime 直接推理，kaldi fbank 用 numpy 实现；与原实现逐样本一致。
- 模型集中管理（`GLASS_VOICE_MODELS`），`download-models` 从官方发布地址下载。
- 评估工具：`metrics.diarization_scores` / `level_gaps` / `cutouts`；`tools/make_test_conversation.py` 用公开样本合成带真值的测试对话。
- 测试：pytest，测试音频在测试中合成；缺少模型时自动跳过。
