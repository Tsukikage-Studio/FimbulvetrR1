# Fimbulvetr

简体中文 | [English](README.en.md)

> 名字取自北欧神话 **Fimbulvetr（芬布尔之冬）**：诸神黄昏降临前先冻住整个世界的严冬。
> 人格名 **霜月（Shimotsuki）** 来自 CLI 聊天模式下 AI 的默认显示名，可用 `--name` 覆盖。

> **定位**：开源版面向研究、教学与全链路技术自证；企业级能力、托管 API 与商业权重另行授权（见 [MODEL_LICENSE.md](MODEL_LICENSE.md)）。

**FrostMol-110M 自研大模型全链路**：分词器 → 预训练 → SFT → DPO 对齐 → GGUF 导出 → 本地 CPU 推理，全部在项目内实现，零外部推理框架依赖。

## 仓库结构

| 目录 | 内容 |
|---|---|
| [`Fimbulvetr/`](Fimbulvetr/README.md) | 本地 CPU 推理引擎（纯 C++20，零第三方依赖）。GGUF v3 解析、Q8_0/Q4_0/Q4_K/F16/F32 量化、AVX2 + 标量双内核、GQA + RoPE + KV cache（fp32/fp16、滑窗、prefix 复用）、QK-RMSNorm、`deepseek2`（MLA + DeepSeekMoE）架构分派、纯 C ABI（`fimbulvetr.h`）、多轮 CLI 对话、性能回归基准、numpy 数值对拍与 CI |
| [`FrostModel/`](FrostModel/README.md) | 训练侧管线（Python / PyTorch）：自训 32k BPE 分词器、语料下载与编码、预训练（`--preset default|300m-deep`，后者带 QK-Norm）、SFT、DPO 对齐、GGUF / HF 导出、评测（ppl / gen / lmeval） |

技术版本号：**FrostModel-F0.1-114M**（写入 GGUF 元数据键 `frostmol.version`，参数量后缀随预设自动生成）。
模型规格：默认 ~114M 参数，12 层 / d=768 / 12 头 / 4 KV 头 / FFN 2560 / 词表 32000 / 上下文 2048；另有 `300m-deep` 预设（32 层 / FFN 3072 / QK-RMSNorm，301.45M）。

## 快速开始

### 1. 构建推理引擎

```bash
cd Fimbulvetr
cmake -G "Visual Studio 17 2022" -A x64 -B build
cmake --build build --config Release
```

产物：`build/Release/fimbulvetr.exe`（CLI）与 `build/Release/fimbulvetr_core.lib`（静态库）。

### 2. 训练与导出（需要 NVIDIA GPU / CUDA）

```bash
cd FrostModel
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt

# 数据 → 分词器 → token 编码（详见 FrostModel/README.md）
.venv\Scripts\python.exe downloadData.py
.venv\Scripts\python.exe trainTokenizer.py
.venv\Scripts\python.exe prepareData.py

# 预训练 → SFT → DPO 对齐（可选）→ 导出 GGUF（可加 --preset 300m-deep 训练深瘦 + QK-Norm 版本）
.venv\Scripts\python.exe train.py --targetTokens 300000000 --noCompile
.venv\Scripts\python.exe sft.py --ckpt checkpoints/final.pt --out checkpoints/sft.pt --noCompile
.venv\Scripts\python.exe makePref.py --ckpt checkpoints/sft.pt --outDir data/pref
.venv\Scripts\python.exe dpo.py --ckpt checkpoints/sft.pt --out checkpoints/dpo.pt
.venv\Scripts\python.exe exportGguf.py --ckpt checkpoints/sft.pt --out export/frostmol-110m-sft-q8_0.gguf --quant q8_0
```

> `--noCompile`：`torch.compile` 在 Windows 上需要社区版 `triton-windows`；没装 triton 时必须加该开关。

### 3. 对话

```bash
# 多轮交互式对话（ChatML 模板）
Fimbulvetr\build\Release\fimbulvetr.exe -m FrostModel\export\frostmol-110m-sft-q8_0.gguf --chat

# 单轮
Fimbulvetr\build\Release\fimbulvetr.exe -m FrostModel\export\frostmol-110m-sft-q8_0.gguf -p "你好" -n 128 --temp 0.7

# 内核数值自检（无需模型）
Fimbulvetr\build\Release\fimbulvetr.exe --selftest

# 可选 KV 能力：fp16 KV cache / 滑窗注意力
set FIMBULVETR_KV_FP16=1
set FIMBULVETR_KV_WINDOW=512
```

纯 C 宿主通过 `fvPrefill` 批量 prefill、`fvSetPrefix` 锁定可复用的 system 前缀（`fvReset` 回卷到前缀，不重复计算）、`fvExpertLoads` 读取 DeepSeekMoE 逐专家负载统计；`deepseek2` 架构的 tiny 夹具与 numpy 参考对拍见 `Fimbulvetr/bench/parity.py`。

权重 / 数据 / checkpoint 等大文件不在仓库中，需按上面流程自行产出。

## CI 与性能基准

- `.github/workflows/ci.yml`：push / PR 自动跑训练侧 `FrostModel/selfTest.py`（预分词 / 数据管线 / 模型 / DPO / QK-Norm 预设），以及 Ubuntu + Windows 的引擎构建、`fimbulvetr --selftest`（AVX2 + 强制标量）、`host_selftest`（Q8_0 / Q4_K / DeepSeek2 / fp16 KV，含 prefix 复用与专家负载检查）、`bench/parity.py` 数值对拍（QK-Norm / deepseek2 MLA+MoE / 滑窗 / fp16 KV）和 tiny GGUF 性能基准（`--min-decode-tok-s 30`、`--min-avx2-speedup 1.15`），并上传基准 JSON artifact
- 本地复现（无需真实权重）：`python FrostModel/makeTestGguf.py --out bench-fixtures/tiny-q8_0.gguf --quant q8_0` 后运行 `python Fimbulvetr/bench/bench.py --exe Fimbulvetr/build/Release/fimbulvetr.exe --model bench-fixtures/tiny-q8_0.gguf --max-tokens 256 --threads 4 --baseline Fimbulvetr/bench/baseline.json`
- 参考基线 `Fimbulvetr/bench/baseline.json`（i7-12700KF 4 线程中位数）：decode ≈366 tok/s、prefill ≈400 tok/s、AVX2/标量 ≈1.97×，容差 30%；`--save-baseline` 可更新基线

## 进一步阅读

- 推理引擎架构、参数与性能：[`Fimbulvetr/README.md`](Fimbulvetr/README.md) · [`Fimbulvetr/docs/推理架构定稿.md`](Fimbulvetr/docs/推理架构定稿.md)
- 训练管线、显存与超参：[`FrostModel/README.md`](FrostModel/README.md)

## 声明

- 模型无安全对齐、无红队测试、无内容过滤，输出不应被当作权威结论；定位为研究、教学与自研全链路的技术演示。
- 所有数据集均为 ModelScope 上的公开资源，按各自的发布条款使用；分发数据或导出权重前需复核数据许可。

## 许可证

- 代码（`Fimbulvetr/`、`FrostModel/` 及脚本）：[Apache License 2.0](LICENSE)
- 模型权重与分词器：[FrostMol 模型许可协议](MODEL_LICENSE.md)（研究、教学、个人非商业免费；商业 API 与产品集成需另行授权）

Copyright 2026 Tsukikage-Studio / JingYiZhang
