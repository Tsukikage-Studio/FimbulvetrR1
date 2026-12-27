# FrostModel — FrostMol-110M 最小自研模型训练侧

简体中文 | [English](README.en.md)

> 技术版本号：**FrostModel-F0.1-114M**（F0.1 = 管线验证版；114M = 实际参数量级。随 GGUF 元数据键 `frostmol.version` 导出）
> 演进规划：[docs/roadmap.html](docs/roadmap.html) — 从技术自证到生产力助手的分阶段路线图（网页版）

从零训练一个 ~114M 参数的 decoder-only 语言模型（自训 BPE 32k 分词器 → 预训练 → SFT → 导出 GGUF），
产物直接喂给自研 C++ 推理引擎 **Fimbulvetr**（`Tools/Fimbulvetr`）在端侧跑，形成「训练 + 推理全链路自研」闭环。

## 规格（ModelConfig 默认值）

| 项 | 值 | 说明 |
|---|---|---|
| 架构 | LLaMA 风格 decoder-only | RMSNorm / rotate-half RoPE / GQA / SwiGLU / 共享词嵌入 |
| 参数 | ~114M（tied embed） | 12 层 · d=768 · 12 头 · KV 4 头 · FFN 2560 · vocab 32000 |
| 上下文 | 2048 | ropeTheta = 10000 |
| 分词器 | 自训 BPE 32k（中文 + 代码 + 游戏语料） | 预分词正则与 Fimbulvetr C++ 逐条对齐 |
| 语料 | chinese-fineweb-edu(cci2) + 游戏攻略 QA | 约 88% 通用 / 12% 游戏领域（QA 重复 3 轮） |
| 训练量 | 2.2B tokens（Chinchilla 20×） | 单卡 16G（RTX 5060 Ti）bf16 |
| 推理对接 | 导出 GGUF（F16 / Q8_0）+ frostmol 架构元数据 | Fimbulvetr 零改动直接加载 |

设计对齐点（与 `Tools/Fimbulvetr/src` 严格一致）：
- 张量命名 `token_embd.weight` / `blk.N.attn_q.weight` / `ffn_gate.weight` … 无 QKV bias、无 QK norm、不导出 `output.weight`（tied）
- 权重维度 GGUF 记法 `[in, out]`，数据按 `[out, in]` 行主序
- 预分词规则 = 内置 `PRETOK_PATTERN`，与 Fimbulvetr C++ `encodeSegment` 逐分支对齐（含缩略词、符号+字母、空白回溯等）；`mirrorPieces` 与 `regexPieces` 已用 3025 条样本比对 0 不一致
- ChatML 模板 `<|im_start|>user\n…<|im_end|>\n<|im_start|>assistant\n`，与 `main.cpp` 一致

## 目录

```
Tools/FrostModel/
  src/
    tok.py          预分词正则 / 字节映射 / BPE 训练 / GGUF 词表元数据提取
    model.py        模型定义 + ModelConfig（与 Fimbulvetr 前向对齐）
    data.py         uint16 memmap 数据集
    corpus.py       游戏 CSV / parquet 语料读取
    ggufWriter.py   GGUF v3 写出器（F32 / F16 / Q8_0）
  downloadData.py   下载语料 → data/raw/
  trainTokenizer.py 自训 BPE 32k → data/tokenizer/tokenizer.json
  prepareData.py    编码语料 → data/tokens/train.bin + val.bin + meta.json
  train.py          预训练主循环（续训 / 验证 / best）
  sft.py            ChatML SFT（alpaca 中文 + 游戏 QA）
  exportGguf.py     导出 Fimbulvetr 可加载的 GGUF
  exportHf.py       导出 HF Llama 格式（safetensors，transformers/lm-eval 直接可用，含与自研前向的数值对拍）
  evalModel.py      评测三合一：val.bin 全量困惑度 / 固定 prompt 贪心生成冒烟 / lm-eval 公共 benchmark 包装
  selfTest.py       轻量自检（预分词正则 + 模型前向）
  scripts/setupEnv.ps1  在项目内创建 .venv 并安装 PyTorch cu128
  scripts/setupEnv.bat  同上，cmd.exe 版（纯 ASCII + CRLF）
```

## 执行顺序（白夜手动触发）

```powershell
# 0) 环境：项目内 .venv（自动探测 py -3.9 / Python 3.9+；Blackwell sm_120 必须 cu128）
#    PowerShell:
powershell -ExecutionPolicy Bypass -File scripts\setupEnv.ps1
#    cmd.exe（本机 PATH 里没有 Python，裸敲 python 会命中 WindowsApps 空壳；用 py -3.9 或这个 bat）:
scripts\setupEnv.bat

# 之后所有命令用 venv 的 python（cmd 下：.venv\Scripts\python.exe，或先跑 .venv\Scripts\activate.bat）
$py = ".venv\Scripts\python.exe"

# 1) 下载语料（约 2.9GB：3 个 cci2 parquet + 游戏攻略 + alpaca SFT）
& $py downloadData.py

# 2) 自训分词器（抽样 400M 字符，几分钟）
& $py trainTokenizer.py

# 3) 自检（可选，确认正则/模型无误）
& $py selfTest.py

# 4) 编码语料为 token bin（2.2B train + 2M val，约 10~30 分钟）
& $py prepareData.py

# 5) 预训练（预期 10~24 小时，视显卡实际吞吐；可 Ctrl+C 断点续训）
& $py train.py --targetTokens 2200000000

# 6) SFT（约 30 分钟）
& $py sft.py --ckpt checkpoints/final.pt --out checkpoints/sft.pt

# 7) 导出 GGUF 并交给 Fimbulvetr 推理
& $py exportGguf.py --ckpt checkpoints/sft.pt --out export/frostmol-110m-sft-q8_0.gguf --quant q8_0
Tools\Fimbulvetr\build\Release\fimbulvetr.exe -m Tools\FrostModel\export\frostmol-110m-sft-q8_0.gguf -p "你好，介绍一下你自己" -n 64

# 8) 导出 HF Llama 格式（transformers / vLLM / lm-eval 直接加载；自带与自研前向的逐点数值对拍）
& $py exportHf.py --ckpt checkpoints/sft.pt --out export/hf-sft

# 9) 评测（见 evalModel.py，三合一）
& $py evalModel.py --ckpt checkpoints/final.pt --mode ppl                  # val.bin 全量困惑度（canonical 口径）
& $py evalModel.py --ckpt checkpoints/final.pt --mode ppl --maxWindows 64  # 快速抽样（训练中监控用）
& $py evalModel.py --ckpt checkpoints/sft.pt --mode gen                    # 固定 prompt 贪心生成冒烟
& $py evalModel.py --ckpt export/hf-sft --mode lmeval --tasks ceval-valid_computer_network  # 公共 benchmark（需 pip install lm-eval）
```

## 关键参数速查

- `prepareData.py --targetTokens 2200000000 --valTokens 2000000 --gameRepeat 3`
- `train.py --seqLen 1024 --microBatch 4 --gradAccum 8`（每步 32768 tokens；显存不足就降 microBatch 到 2、gradAccum 提到 16，总 token 不变）
- `train.py --resume checkpoints/latest.pt` 断点续训
- `exportGguf.py --quant f32|f16|q4_0|q8_0`（Q8_0 权重约 115MB，Q4_0 约 63MB，F16 约 220MB；Q4_0 与引擎 quant.h 反量化公式逐位对拍）
- `exportHf.py --dtype float32|bfloat16`（默认 f32 保评测位精度；对拍阈值 1e-3，超了会退出码 1）
- `evalModel.py --mode ppl`（canonical）vs `--maxWindows N`（抽样，日志标注 SAMPLED）；`--mode lmeval` 走 HF 目录

## 注意

- 训练日志里的 `val loss`：0.5B 量级的小模型 2.2B tokens 后 loss 大致落在 2.6~3.2（32k 中文词表），生成能成句但不保证事实正确；这是「纯技术自证 demo」的预期水位。
- 模型权重、token bin、data/raw 都在本目录下（`data/`、`checkpoints/`、`export/`），不入 P4，仅本地/演示使用。
- 推理侧无需改动：Fimbulvetr 读 GGUF 的 `general.architecture=frostmol` 那套元数据，本导出器已按 `gguf.cpp` / `model.cpp` / `tokenizer.cpp` 逐字段对齐。

## 许可证

- 训练代码：[Apache License 2.0](../LICENSE)
- 模型权重与分词器：[FrostMol 模型许可协议](../MODEL_LICENSE.md)

Copyright 2026 Tsukikage-Studio / 白夜（frost-zjy）
