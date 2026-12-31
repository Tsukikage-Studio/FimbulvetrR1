# FrostModel — FrostMol-110M 最小自研模型训练侧

简体中文 | [English](README.en.md)

> 技术版本号：**FrostModel-F0.1-114M**（F0.1 = 管线验证版；114M = 实际参数量级。随 GGUF 元数据键 `frostmol.version` 导出）
> 演进规划：[docs/roadmap.html](docs/roadmap.html) — 从技术自证到生产力助手的分阶段路线图（网页版）

从零训练一个 ~114M 参数的 decoder-only 语言模型（自训 BPE 32k 分词器 → 预训练 → SFT → DPO 对齐 → 导出 GGUF），
产物直接喂给自研 C++ 推理引擎 **Fimbulvetr**（`Tools/Fimbulvetr`）在端侧跑，形成「训练 + 推理全链路自研」闭环。

## 规格（ModelConfig 默认值）

| 项 | 值 | 说明 |
|---|---|---|
| 架构 | LLaMA 风格 decoder-only | RMSNorm / rotate-half RoPE / GQA / SwiGLU / 共享词嵌入 |
| 参数 | ~114M（tied embed） | 12 层 · d=768 · 12 头 · KV 4 头 · FFN 2560 · vocab 32000 |
| 上下文 | 2048 | ropeTheta = 10000 |
| 分词器 | 自训 BPE 32k（中文 + 代码 + 游戏语料） | 预分词正则与 Fimbulvetr C++ 逐条对齐 |
| 语料 | chinese-fineweb-edu(cci2) + 游戏攻略 QA | ~88% 通用 / 12% 游戏领域（QA 重复 3 轮）；编码前经清洗 / 质量过滤 / 精确 + MinHash 近似去重 |
| 训练量 | 2.2B tokens（Chinchilla 20×） | 单卡 16G（RTX 5060 Ti）bf16 |
| 推理对接 | 导出 GGUF（F16 / Q8_0）+ frostmol 架构元数据 | Fimbulvetr 零改动直接加载 |

### 模型预设（`src/model.py` → `PRESETS`，`train.py --preset` 选择）

| 名称 | 配置 | 参数量（tied） | 说明 |
|---|---|---|---|
| `default` | 12 层 · d=768 · 12 头 / 4 KV · FFN 2560 · ctx 2048 | ~114.25M | F0.1 默认规格 |
| `300m-deep` | 32 层 · d=768 · 12 头 / 4 KV · FFN 3072 · ctx 2048 · `qkNorm=True` | 301.45M | 深瘦 + per-head QK-RMSNorm（RoPE 前按头 RMSNorm，权重 ones 初始化） |
| `114m-qknorm` | 同 `default` · `qkNorm=True` | ~114.25M | S2.1 获胜配置（30M 快筛 NLL −0.065，超过 2σ 阈值） |

设计对齐点（与 `Tools/Fimbulvetr/src` 严格一致）：
- 张量命名 `token_embd.weight` / `blk.N.attn_q.weight` / `ffn_gate.weight` … 无 QKV bias、不导出 `output.weight`（tied）；默认无 QK norm，`qkNorm=True` 时额外导出每层 `attn_q_norm.weight` / `attn_k_norm.weight`（长 head_dim）并写 `frostmol.attention.qk_norm=1`
- `exportHf.py` 仅支持 `qkNorm=False` 的 checkpoint（HF Llama 无 per-head QK-Norm，遇到会明确报错并提示改用 `exportGguf.py`）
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
    quality.py      文档清洗 + 规则质量过滤 + 文档摘要（去重 / val 分派哈希）
    dedup.py        精确去重（blake2b-128）+ MinHash-LSH 近似去重
    ggufWriter.py   GGUF v3 写出器（F32 / F16 / Q8_0 / Q4_0 / Q4_K）
  downloadData.py   下载语料 → data/raw/
  trainTokenizer.py 自训 BPE 32k → data/tokenizer/tokenizer.json
  prepareData.py    数据管线（清洗/过滤/去重/文档边界）+ 编码 → data/tokens/train.bin + val.bin + meta.json
  train.py          预训练主循环（续训 / 验证 / best）
  runExp.py         实验运行器：experiments/<id>/ 隔离目录 + exp.json + train.log + metrics.jsonl
  sft.py            ChatML SFT（alpaca 中文 + 游戏 QA）
  makePref.py       生成 DPO 偏好对（SFT 参考回答 = chosen，SFT 采样 = rejected）
  dpo.py            DPO 对齐训练（冻结参考模型，只训策略）
  makeTestGguf.py   生成确定性 tiny GGUF（CI / 性能基准 / 数值对拍夹具；支持 --arch frostmol|fimbulvetr、--qkNorm）
  exportGguf.py     导出 Fimbulvetr 可加载的 GGUF
  exportHf.py       导出 HF Llama 格式（safetensors，transformers/lm-eval 直接可用，含与自研前向的数值对拍）
  evalModel.py      评测三合一：val.bin 全量困惑度 / 固定 prompt 贪心生成冒烟 / lm-eval 公共 benchmark 包装
  evalExp.py        两套冻结 val 口径运行器（新 2.0M val + 1.63M frozen 锚点）→ eval.json + eval_log.jsonl
  selfTest.py       轻量自检（预分词正则 + 数据管线 + 模型前向 + DPO 损失 + QK-Norm/300m-deep 预设）
  scripts/setupEnv.ps1  在项目内创建 .venv 并安装 PyTorch cu128
  scripts/setupEnv.bat  同上，cmd.exe 版（纯 ASCII + CRLF）
  scripts/runResumable.ps1  长训断线监督：异常退出后带 --autoResume 自动重启续训
```

## 执行顺序（手动触发）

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

# 4) 数据管线（清洗 / 质量过滤 / 精确 + MinHash 近似去重 / 文档边界）+ 编码为 token bin（约 10~30 分钟）
& $py prepareData.py

# 5) 预训练（预期 10~24 小时，视显卡实际吞吐；可 Ctrl+C 断点续训）
& $py train.py --targetTokens 2200000000

# 6) SFT（约 30 分钟）
& $py sft.py --ckpt checkpoints/final.pt --out checkpoints/sft.pt

# 6.5) DPO 对齐（可选：SFT 模型采样 rejected + 参考回答 chosen 生成偏好对，再训练）
& $py makePref.py --ckpt checkpoints/sft.pt --outDir data/pref
& $py dpo.py --ckpt checkpoints/sft.pt --out checkpoints/dpo.pt

# 7) 导出 GGUF 并交给 Fimbulvetr 推理（DPO 后把 --ckpt 换成 checkpoints/dpo.pt）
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

- `prepareData.py --targetTokens 2200000000 --valTokens 2000000 --valPermille 2 --gameRepeat 3`
- 数据管线（默认全开，`meta.json` 的 `pipeline` 段记录每篇文档的过滤/去重/截断统计）：
  - 清洗：统一换行、去控制符/零宽符/`\ufffd`；质量规则：`--minChars 50`（太短）、`--maxBadRatio 0.02`（坏字符比）、`--minCjkRatio 0.02`（非中文）、`--maxJunkRatio 0.4`（无效字符比）、`--minUniqueLineRatio 0.5`（重复行）、`--minUniqueNgramRatio 0.3`（重复 n-gram）
  - 去重：精确（blake2b-128 摘要集合）+ MinHash-LSH（5-byte shingle、32 维签名、8 bands × 4 rows，`--nearThreshold 0.8`）
  - 文档边界：每篇独立编码（不跨文档 BPE 合并），超 `--maxDocTokens 4096` 截断，末尾统一追加 `<|endoftext|>`
  - val 切分：按文档摘要哈希确定性分配（`--valPermille` 千分比），与 train 文档级互斥（旧版 val 文档会同时出现在 train 的泄漏已修掉）
  - A/B 开关：`--noClean` / `--noQuality` / `--noDedup` / `--noNearDedup`；`--maxDocs N` 只扫描前 N 篇通用文档做快速试跑
- `train.py --seqLen 1024 --microBatch 4 --gradAccum 8`（每步 32768 tokens；显存不足就降 microBatch 到 2、gradAccum 提到 16，总 token 不变）
- `train.py --preset default|300m-deep`（300m-deep = 32 层 / FFN 3072 / QK-RMSNorm；续训时自动校验 checkpoint 配置与 preset 一致）
- `train.py --resume checkpoints/latest.pt` 断点续训；`--autoResume` 自动挑选 `outDir` 中步数最高的 `latest.pt`/`best.pt`/`final.pt` 续训（保存模型 + 优化器 + RNG，样本顺序可精确接上；已完成则不重启）
- `scripts/runResumable.ps1 -ExpId <id> -TrainArgs "--preset 114m-s2 ..."` 长训断线监督：子进程异常退出后按 `--saveEvery` 落盘的最新 checkpoint 自动重启续训，事件记 `supervisor.log`；创建 `experiments/<id>/STOP` 文件可在下一次重启前优雅停止
- `train.py --override key=value`（可重复；模型键 = `ModelConfig` 字段如 `nLayer`/`qkNorm`/`ropeTheta`，训练键 = `lr`/`seqLen`/`betas` 等；`--configJson path.json` 支持扁平或 `{model,train,overrides}`）——不改代码跑形状/超参实验
- `train.py --evalWindows 32`（默认：固定 val 前 32 个窗口做训练中验证，确定性可比；`0` 回退旧的随机 `--evalIters`）；`--expId <id>` 追加 `metrics.jsonl`；`--benchSteps N` 只跑 N 步并把吞吐/峰值显存写 `bench.json`
- `runExp.py --id <id> --note "..." -- --preset default --override lr=8e-4 ...`：输出到 `experiments/<id>/`（`exp.json` / `train.log` / `metrics.jsonl` / checkpoint），不覆盖 `checkpoints/`
- `exportGguf.py --quant f32|f16|q4_0|q4_k|q8_0`（Q8_0 权重约 115MB，Q4_0 / Q4_K 约 63MB，F16 约 220MB；Q4_0 与引擎 quant.h 反量化公式逐位对拍，Q4_K 为 ggml 超块 256 值/144 字节、file_type 14 = Q4_K_S；`qkNorm=True` 的 checkpoint 会额外写 `attn_q_norm` / `attn_k_norm` 与 `frostmol.attention.qk_norm=1`，`frostmol.version` 按实际参数量自动生成如 `FrostModel-F0.1-301M`）
- `makePref.py --ckpt checkpoints/sft.pt --numPairs 1000 --maxNew 80 --temp 0.9 --valCount 100`（输出 `data/pref/{train,val}.jsonl` + `meta.json`）
- `dpo.py --ckpt checkpoints/sft.pt --beta 0.1 --lr 5e-7 --epochs 1 --microBatch 2 --gradAccum 4`（`--refCkpt` 可另指参考模型；`--maxSteps` 用于快速冒烟）
- `exportHf.py --dtype float32|bfloat16`（默认 f32 保评测位精度；对拍阈值 1e-3，超了会退出码 1）
- `evalModel.py --mode ppl`（canonical）vs `--maxWindows N`（抽样，日志标注 SAMPLED）；`--mode lmeval` 走 HF 目录
- `evalExp.py --ckpt checkpoints/final.pt [--gen]`：一次跑两套口径——新 val `data/tokens/val.bin`（2.0M，主判定）+ 跨语料锚点 `experiments/frozen_val_912m.bin`（1.63M）；`checkpoints/*` 写 `experiments/baseline/eval_<stem>.json`，`experiments/<id>/*` 写该目录 `eval.json`，并追加 `experiments/eval_log.jsonl`

## 数据管线实测

S1 扩容语料（8 × cci2 分片 = 2,400,000 篇，单分片 300,000 篇约 900MB，共 ≈7.48GB + 游戏 QA 49,428 条），`prepareData.py --targetTokens 2200000000 --valTokens 2000000 --valPermille 2 --gameRepeat 3` 用时 **1199.7 s**：

- 通用语料扫描 2,217,300 篇（达到 2.2B train 目标即停扫）：质量过滤拒绝 522 篇（`repeated_lines` 440 / `bad_chars` 114 / `junk_heavy` 23 / `low_cjk` 26 / `too_short` 2 / `repetitive` 1），MinHash 近似重复 903 篇（精确重复 0，cci2 源本身已去重），超 4096 token 截断 29,863 篇（1.3%），接受 2,213,504 篇（trainDocs 2,211,347 / valDocs 2,157）
- val 上限 `--valTokens 2000000` 先到：`valOverflow=2286` 篇按设计丢弃（不回流 train，保证文档级互斥）
- 游戏 QA 49,428 条：精确重复 10,103 条（20.4%）+ 近似重复 429 条 + 过滤 96 条（`too_short` 85 / `junk_heavy` 11）→ 38,800 条进入 3 轮重放（48.9M tokens，旧无去重管线 68.4M）
- 产出：train **2,200,105,339** tokens（4.40GB uint16 bin；通用 2,151,225,760 + 游戏 48,879,579）+ val **2,000,613** tokens（4.00MB bin，2,157 篇；新 val 的前 1,628,056 tokens 与旧 912M 语料 val 完全一致，其后为 361 篇新增文档）
- 历史对照（F0.1 首版 3 分片 912M 语料）：用时 474.8 s，train **912.0M** tokens（通用 863.1M + 游戏 48.9M）+ val **1.63M** tokens（1,796 篇；旧 val 已冻结为 `experiments/frozen_val_912m.bin`）
- 所有阈值与开关写进 `meta.json` 的 `pipeline` 段；`--noClean/--noQuality/--noDedup/--noNearDedup` 可做 A/B（20000 篇冒烟：开管线 67.9M tokens / 31.3 s，关管线 87.0M tokens / 17.7 s，差额主要来自游戏重复剔除）

## DPO 对齐轮

- 数据：`makePref.py` 复用 SFT 的 alpaca + 游戏 QA 题面；chosen = 参考回答，rejected = SFT checkpoint 温度采样（on-policy，默认 `--maxNew 80 --temp 0.9 --topK 40 --topP 0.9`），按 `--valCount` 切出验证集并写 `data/pref/meta.json`
- 训练：`dpo.py` 实现标准 DPO 损失 `-log sigmoid(β·[(logπw−logπl)−(logπref_w−logπref_l)])`，log-prob 只累加回复 token（prompt 位掩码）；参考模型为冻结的初始 SFT 权重（`--refCkpt` 可另指），验证输出 loss / 偏好准确率 / margin
- checkpoint 字段与 `sft.py` 兼容（`model` / `config` / `step`，另记 `dpo=true`、`dpoBeta`），可直接导出 GGUF 或跑 `evalModel.py`
- 冒烟：RTX 5060 Ti 上 20 条偏好对生成约 21s，3 步 DPO 约 10s；`selfTest.py` 用 tiny 模型校验解析公式与损失下降

## 注意

- 训练日志里的 `val loss`：0.5B 量级的小模型 2.2B tokens 后 loss 大致落在 2.6~3.2（32k 中文词表），生成能成句但不保证事实正确；这是「纯技术自证 demo」的预期水位。
- 模型权重、token bin、data/raw 都在本目录下（`data/`、`checkpoints/`、`export/`），不入 P4，仅本地/演示使用。
- 推理侧无需改动：Fimbulvetr 读 GGUF 的 `general.architecture=frostmol` 那套元数据，本导出器已按 `gguf.cpp` / `model.cpp` / `tokenizer.cpp` 逐字段对齐。

## 许可证

- 训练代码：[Apache License 2.0](../LICENSE)
- 模型权重与分词器：[FrostMol 模型许可协议](../MODEL_LICENSE.md)

Copyright 2026 Tsukikage-Studio / JingYiZhang
