# 长上下文扩展路线（2048 → 300K）

> 目标：把自研模型的有效上下文从 2048 渐进扩到 300K，且全窗口质量达标（分段 ppl 平滑 + 长程检索/推理评测通过）。
> 本文是路线规划，不是已排期任务；各阶段设验收门，不达标不进下一档。

## 一、现状盘点（2026-12-31）

**训练侧（FrostModel）**

| 项 | 现状 | 与长上下文的差距 |
|---|---|---|
| `ctxLen` | 2048（所有正式 preset，`src/model.py:37,79,108,112`） | 起点，路线图按 ×4 逐档扩 |
| `ropeTheta` | 10000（默认）/ 100000（`114m-s2`、`fimbul-*`） | 已在 100k 档，对长距离位置分辨有利 |
| 训练 `seqLen` | 历史预训练 1024，未吃满 2048 窗口 | 必须先吃满当前窗口再谈扩窗 |
| SFT 长度 | `makePref` maxPrompt 512 + maxReply 768 = 1280 > seqLen 1024，静默跳过长样本（algorithm-iteration-plan 已记录） | P0 必修 |
| 数据管线 | `prepareData --maxDocTokens` 默认 4096，超长截断 | 扩窗后每档需同步放大并重建长文档语料 |

**推理引擎（Fimbulvetr）——地基比预期好，三大件已就位**

1. **MLA**（`kvLoraRank` 压缩 KV，rope 只作用于 `qkRopeDim` 段）：KV cache 体积小 ~1 个数量级，且**非 rope 段不带位置编码**，天然对位置外插友好；
2. **逐层滑动窗口**（`{arch}.attention.slide_window` / `layer_{l}.slide_window`，`FIMBULVETR_KV_WINDOW`）：128K+ 的混合注意力架构不用改引擎核心；
3. **逐层 GDN 线性注意力混合**（`attention.layer_{l}.gdn=1`）：线性态适合承载超长程"背景记忆"。

## 二、总原则

- **渐进倍增**：2048 → 8K → 32K → 128K → 300K，每档先"外插评测"确认不崩，再花算力续训；
- **质量门驱动**：每档设验收门（§五），包括分段 ppl 曲线不得出现长距离断崖、NIAH 各深度召回达标；
- **训练与引擎同步**：每档先跑引擎 parity + 显存评估（沿用 architecture-progression 的契约），再开续训；
- **YaRN 优先于单纯加 theta**：每档扩展用 YaRN（attention scale 插值）而非纯 NTK 外推，质量明显更稳。

## 三、阶段路线

### P0 地基修复（窗口 2048 吃满，不扩窗）

- 修 SFT 长度 bug：`makePref` 的 maxPrompt+maxReply 与 seqLen 对齐，消除静默跳样本；
- 预训练 `--seqLen` 提到 2048，把当前窗口训满；
- `prepareData` 全语料重跑，`maxDocTokens ≥ 4096` 保持；
- 产出：同一架构在 seqLen=1024 vs 2048 下的 val loss 对比，作为后续所有扩窗实验的基线。

### P1 扩到 8K（×4）

- 训练：preset `ctxLen=8192`；用 **YaRN**（缩放因子 s=4，中等插值参数）在 2048 checkpoint 上续训 30~50B token 长文档混合语料（新书/长文 + 原语料按长度分桶配比，短语料保底防短文回退）；
- 数据：`maxDocTokens ≥ 16384`，长文档来源优先书、代码仓库拼接、长篇论坛串；
- 引擎：**attention kernel 必须改为分块（flash-attention 式 tiling）计算，禁止物化 n² 矩阵**——8K² 已可接受但 32K 起不可行，此改动是 P2 的前置；
- 验收门：YaRN 外插（不续训）在 8K 的 ppl 相比训练窗劣化 < 10%；续训后 8K 分段 ppl 与 2K 基线平滑衔接；parity.py 通过。

### P2 扩到 32K（×4）

- 训练：YaRN s=4 再续训；此时应换用 `fimbul-460m-*`（MLA）主力 preset——KV cache 与位置外插两项优势在 32K+ 开始变现；
- 数据：建立**长文档语料库**（≥ 32K token 文档 ≥ 数万篇），这是全路线最稀缺的资源，建议提前采购/爬取/整理；
- 引擎：KV cache int8 量化（MLA latent 量化友好）；prefill 分块；
- 显存预算（460M MLA，fp16 KV ≈ (512+32)×2B×24 层 ≈ 26KB/token）：32K ≈ 0.85GB，可单卡舒适运行；
- 验收门：NIAH（多深度 × 多 key）在 32K 全深度召回 ≥ 95%；32K 分段 ppl 无断崖。

### P3 扩到 128K（×4，架构变更档）

- **必须引入混合注意力**，纯全注意力在此档训练/推理算力不可行：
  - 逐层滑窗（引擎已支持）：多数层 local window 4K~8K；
  - 少数层（每 4~6 层 1 层）保持 global + attention sink tokens；
  - 可选：把若干层切到已支持的 GDN 线性注意力，承载跨文档级长程状态；
- 训练：拓扑变更需要续训适配（local 层牺牲的全局视野由 global 层 + sink 补偿），语料以 32K~128K 长文档为主；
- 引擎：滑窗 + global 层的 KV cache 生命周期管理（local 层滑出即弃）；int8 KV 保留；
- 显存预算：128K ≈ 3.4GB（fp16 KV），单卡 24GB 可行；
- 验收门：NIAH 128K 召回 ≥ 90%（允许局部层拓扑下比 32K 档略降）；长文档摘要/多跳 QA 评测建立基线。

### P4 扩到 300K（LongRoPE 路线 + 工程兜底）

- **不直接在 300K 续训**（算力不可行）。走 LongRoPE 式路线：
  1. 在 64K 窗口用 YaRN 做短程微调（数百步即可）；
  2. 优化非均匀 RoPE 插值策略后**直接外插**到 300K 推理；
  3. 用 300K 长文档少量续训（10~20B token）补齐外插损失；
- 架构：P3 的混合注意力直接沿用，local 窗口占比可进一步加大，300K 全局信息靠 global 层 + GDN 线性态 + （可选）检索增强；
- 引擎：300K prefill 必须分块 + 滑窗，单步 decode 只对 local 窗 + global 索引做注意力；KV cache 300K ≈ 7.9GB fp16 / ~4GB int8，24GB 单卡可行但建议 KV offload 分层；
- 验收门：NIAH 300K 召回 ≥ 80%；300K 文档的多跳 QA/摘要可用；全档位 ppl 曲线单调平滑。

## 四、评测体系（每档固定跑，结果落 `docs/` 或 bench 报告）

| 评测 | 工具/方式 | 通过标准 |
|---|---|---|
| 分段 ppl 曲线 | `evalModel.py`/`evalExp.py` 扩展为按 token 位置分桶统计 | 长距离桶 ppl 相对短距离劣化 < 2× |
| NIAH（大海捞针） | 新增 bench 脚本，多深度×多针×多 query 类型 | 见各档验收门 |
| RULER 子集 | 多跳检索、变量追踪、聚合 QA | 每档设阈值 |
| 引擎 parity | `Fimbulvetr/bench/parity.py` | 逐档必过，窗口参数进 fixture |
| 显存/吞吐 | 引擎 bench，记录 prefill/decode tok/s | 每档留档，作为下一档预算输入 |

## 五、风险与决策门

1. **300K 全注意力不可行是硬约束**：P3 的混合注意力是必经之路，不是可选项；架构变更意味着所有下游 checkpoint 需要 re-adapt 续训。
2. **长语料是最稀缺资源**：P2 起的长文档语料库建设要早启动，数据不到位一切续训都是空转。
3. **小模型长上下文利用率天然偏低**：460M 的 300K 应定位为"可靠的长文检索 + 摘要 + 关键段推理"，不要对标百 B 模型的全窗口精细推理；若质量门在 P3/P4 反复不过，允许把路线终值下调（128K 收口）而非硬冲。
4. **YaRN 参数是每档一次的超参搜索**：s 固定 ×4，但 α/β 插值参数需要小规模扫，别跨档复用。
5. **算力档位感**：P1/P2 量级在单卡周级；P3 拓扑变更 + P4 长语料续训进入多卡月级，开工前按当时算力盘面重估。

## 六、与既有规划的衔接

- `docs/roadmap.html` 已列 ctxLen 2048→4096 + theta 100k——本文将其并入 P0/P1（直接以 8K 为第一扩窗档，4096 作为 P0 顺带验证点可跳过）；
- `docs/architecture-progression.html` 的"扩窗先跑 parity + VRAM 评估"契约在每档维持不变；
- S2.x 已定稿的 qkNorm + theta 100k 配方与长上下文方向正交，P1 起主力 preset 建议统一收敛到 `fimbul-460m-*`（MLA）。
