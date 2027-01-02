# Fimbulvetr（芬布尔之冬）

简体中文 | [English](README.en.md)

> 名字取自北欧神话 **Fimbulvetr（芬布尔之冬）**：诸神黄昏降临前先冻住整个世界的严冬。`fimbulvetr.exe` 可简称 `fimbul`。

自研大模型 FrostMol 的本地 CPU 推理引擎（纯 C++20，零第三方依赖）。

- **模型**：`FrostModel/` 预训练 + SFT → `exportGguf.py` 导出 GGUF → 本引擎加载推理，权重 / 分词器 / 数据 / 评测全部自研。当前技术版本号 **FrostModel-F0.1-114M**（随 GGUF 元数据键 `frostmol.version` 落盘；训练侧详情见 [`../FrostModel/README.md`](../FrostModel/README.md)）。
- **引擎**：从零实现，无外部推理框架依赖；模型结构声明完全来自 GGUF 元数据。

## 状态

| 项 | 状态 |
|---|---|
| GGUF v3 解析、稠密 Transformer 前向（GQA + RoPE + KV cache + SwiGLU + QK-RMSNorm） | 🟢 已跑通 |
| Q8_0 / Q4_0 / Q4_K / F16 / F32 标量 + AVX2 内核，运行期 CPUID 分派 | 🟢 已跑通（`--selftest` AVX2 vs 标量最大差 4.3e-6，含 Q4_K 超块 256 值/144 字节） |
| `fimbulvetr_core` 静态库拆分 + `fimbulvetr.h` 纯 C ABI | 🟢 库随 Release 构建产出；`examples/hostSelftest.c` 纯 C 宿主自验 PASS（全 ABI 函数 + 确定性重放，Q8_0/Q4_0/Q4_K 量化） |
| 自研 114M 模型端到端（训练 → 导出 → 推理） | 🟡 训练侧就绪：BPE 32k 分词器已训成、token 数据 0.96B（3 分片，可补到 8 分片 ≈2.2B），预训练待跑；导出含 `frostmol.version=FrostModel-F0.1-114M` |
| 批量 prefill（prompt 只算一次 lm_head）+ prefix KV cache（--chat 逐轮增量） | 🟢 已跑通（A/B 输出逐字一致） |
| Q4_0 导出器（`exportGguf.py --quant q4_0`，与 quant.h 逐位对拍） | 🟢 已跑通 |
| Q4_K 导出器（`exportGguf.py --quant q4_k`，ggml Q4_K_S，file_type 14） | 🟢 已跑通（约 63MB；标量/AVX2 自检通过，导出模型加载生成正常） |
| mmap 只读映射权重加载（不拷贝整文件、按需分页、多进程共享页缓存） | 🟢 已跑通（`FIMBULVETR_NO_MMAP=1` 回退整文件读入，A/B 输出逐字一致） |
| 性能回归基准（`bench/bench.py` + `bench/baseline.json`）与 GitHub Actions CI | 🟢 已跑通（tiny 夹具 Q8_0 4 线程 ≈366 tok/s，AVX2/标量 ≈1.97×；CI 构建 + 内核/宿主自检 + 基准） |
| KV cache 能力补齐：C ABI `fvPrefill` / `fvSetPrefix` / `fvLogits` / `fvPast`，可选 fp16 KV cache、滑窗环形缓冲 | 🟢 已跑通（`host_selftest` 校验 prefix 复用与全量 prefill logits 差 <1e-4；`FIMBULVETR_KV_FP16=1` / `FIMBULVETR_KV_WINDOW=N` 与 numpy 参考对拍通过） |
| 架构分派：`general.architecture` → `frostmol`（稠密）/ `fimbulvetr`（MLA + MoE） | 🟢 已跑通（`fimbulvetr` 加载 `attn_q_a/q_a_norm/q_b`、`attn_kv_a_mqa/kv_a_norm/kv_b`、`ffn_gate_inp`、`ffn_*_exps`、`ffn_*_shexp`；tiny 夹具与 numpy 参考 logits 最大差 ~1e-7） |
| MoE：细粒度 top-k 路由（softmax→top-k→归一化）+ 共享专家 + 逐专家负载统计（`fvExpertLoads`） | 🟢 已跑通（`host_selftest` 校验各层负载之和与 token 数一致；`fvReset` 清零） |
| 数值对拍脚本 `bench/parity.py`（引擎 logits vs 纯 numpy 参考） | 🟢 已跑通（frostmol QK-Norm / fimbulvetr 常规、滑窗、fp16 KV 均 PASS，接入 CI） |

## 构建

Linux / macOS（bash / zsh；Linux 需 g++/clang++，macOS 需 Xcode Command Line Tools；x86_64 启用 AVX2，32 位 x86、Apple Silicon 等非 x86_64 主机及 macOS 通用二进制自动走标量内核）：

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

Windows（VS 2022 x64；CMD 与 PowerShell 命令相同）：

```bat
cmake -G "Visual Studio 17 2022" -A x64 -S . -B build
cmake --build build --config Release
```

产物：Linux/macOS 为 `build/fimbulvetr`、`build/host_selftest`、`build/libfimbulvetr_core.a`；Windows 为 `build\Release\fimbulvetr.exe`、`build\Release\host_selftest.exe`、`build\Release\fimbulvetr_core.lib`。

引擎逻辑全部收在 `fimbulvetr_core`，对外稳定边界是纯 C ABI 头 `src/fimbulvetr.h`；CLI 只是它的一个调用方。AVX2 内核单独编译单元（`/arch:AVX2`），运行期用 CPUID + XGETBV 检测，不支持时自动退回标量实现；环境变量 `FIMBULVETR_NO_AVX2=1` 可强制标量做 A/B。

架构约定、语言边界与 P0/P1/P2 里程碑见 [`docs/推理架构定稿.md`](docs/推理架构定稿.md)。

## 性能回归基准（CI）

`FrostModel/makeTestGguf.py` 生成确定性 tiny GGUF（12 层 / d=512 / FFN 1536 / ctx 320 / 字节级词表，约 38MB Q8_0），无需真实权重即可覆盖加载、全量化内核与前向；`bench/bench.py` 解析 CLI 的 `[load]` / `[gen]` 计时行输出 JSON 并做回归判定：

```bash
# Linux / macOS（bash / zsh；需 numpy，缺则 python3 -m pip install numpy）
python3 ../FrostModel/makeTestGguf.py --out ../bench-fixtures/tiny-q8_0.gguf --quant q8_0
python3 bench/bench.py --exe build/fimbulvetr --model ../bench-fixtures/tiny-q8_0.gguf \
    --max-tokens 256 --threads 4 --baseline bench/baseline.json
```

```bat
REM Windows CMD（裸 python 若是 Store 空壳请用下面 venv 解释器）
..\FrostModel\.venv\Scripts\python.exe ..\FrostModel\makeTestGguf.py --out ..\bench-fixtures\tiny-q8_0.gguf --quant q8_0
..\FrostModel\.venv\Scripts\python.exe bench\bench.py --exe build\Release\fimbulvetr.exe --model ..\bench-fixtures\tiny-q8_0.gguf --max-tokens 256 --threads 4 --baseline bench\baseline.json
```

```powershell
# Windows PowerShell（PS 5.1 不支持 &&，逐行执行；裸 python 若是 Store 空壳请用 venv 解释器）
& ..\FrostModel\.venv\Scripts\python.exe ..\FrostModel\makeTestGguf.py --out ..\bench-fixtures\tiny-q8_0.gguf --quant q8_0
& ..\FrostModel\.venv\Scripts\python.exe bench\bench.py --exe build\Release\fimbulvetr.exe --model ..\bench-fixtures\tiny-q8_0.gguf --max-tokens 256 --threads 4 --baseline bench\baseline.json
```

> Windows 上 PATH 里的裸 `python` 可能落在 Microsoft Store 别名空壳（运行无输出，退出码 49）；请显式用项目 venv 的 `..\FrostModel\.venv\Scripts\python.exe`（或 `py -3.9`）。Linux/macOS 用 `python3` 或项目 venv 的 `../FrostModel/.venv/bin/python`。完整四步自验（Linux/macOS、Windows CMD、Windows PowerShell 三种写法）见 [`docs/推理架构定稿.md`](docs/推理架构定稿.md) §7。

- 机器无关检查：`--min-decode-tok-s` 绝对下限；`--min-avx2-speedup` 用 `FIMBULVETR_NO_AVX2=1` 同模型 A/B 比值（纯标量主机自动跳过）
- 同机回归：`--baseline bench/baseline.json` 按 `tolerancePct` 比较 decode / prefill；参考机（i7-12700KF 4 线程，7 次中位数）decode ≈366 tok/s、prefill ≈400 tok/s、AVX2/标量 ≈1.97×，容差 30%
- 更新基线：加 `--save-baseline bench/baseline.json`
- CI（`.github/workflows/ci.yml`）：Ubuntu + Windows 全量构建与测试，另加 macOS 轻量档（`macos-15-intel`：Apple Clang x86_64 构建 + `--selftest` + `host_selftest`）与 Ubuntu 上的 `FIMBULVETR_X86=0` 纯标量编译检查（覆盖非 x86 预编译分支）；全量档含 `--selftest`（AVX2 / 强制标量）、`host_selftest`（Q8_0 / Q4_K / Fimbulvetr / fp16 KV）、数值对拍（`bench/parity.py`：QK-Norm / fimbulvetr MLA+MoE / 滑窗 / fp16 KV）、tiny 基准阈值（≥30 tok/s、AVX2 ≥1.15×），并上传基准 JSON artifact

## 用法（CLI）

```bash
# 单轮对话（按 GGUF 内嵌 chat_template 组装；自研模型为 ChatML）
fimbulvetr.exe -m export\frostmol-110m-sft-q8_0.gguf -p "你好" -n 128 --temp 0.7

# 自定义 system 提示
fimbulvetr.exe -m <model.gguf> -p "你好" --system "You are a helpful assistant."

# 贪心解码（确定性）
fimbulvetr.exe -m <model.gguf> -p "你好" --temp 0

# 只分词 + 往返校验
fimbulvetr.exe -m <model.gguf> --tokenize -p "你好，世界"

# 纯续写（不套模板）
fimbulvetr.exe -m <model.gguf> -p "Once upon a time" --raw

# 内核数值自检（AVX2 vs 标量，无需模型）
fimbulvetr.exe --selftest

# 直接按 token id 输入并打印末位 logits（数值对拍 / 调试）
fimbulvetr.exe -m <model.gguf> --ids 1,2,3,4 --dump-logits
```

| 参数 | 说明 | 默认 |
|---|---|---|
| `-m, --model` | GGUF 模型路径 | 必填 |
| `-p, --prompt` | 提示词 | - |
| `-n, --max-tokens` | 最多生成 token 数 | 128 |
| `--temp` | 采样温度，0=贪心 | 0.7 |
| `--top-k` / `--top-p` | 截断采样 | 40 / 0.9 |
| `--threads` | CPU 线程数 | 硬件并发（上限 16） |
| `--ctx` | 上下文长度上限 | 2048 |
| `--seed` | 随机种子 | 42 |
| `--raw` | 不套 ChatML 模板 | off |
| `--system` | 覆盖 ChatML system 提示 | 按模板自动 |
| `--tokenize` | 分词调试 | off |
| `--ids` | 逗号分隔 token id 列表（跳过分词，直接输入） | - |
| `--dump-logits` | 打印最后一个输入位置的 logits（配合 `--ids` 对拍） | off |
| `--selftest` | SIMD/标量内核数值对比 | off |

## 用法（OpenAI 兼容服务，阶段二/三）

```bash
cmake --build build --config Release --target fimbulvetr_shared   # 产出 fimbulvetr.dll
python server/server.py --dll build/Release/fimbulvetr.dll \
    --model export/frostmol-110m-sft-q8_0.gguf --sessions 8 --port 8080
# 依赖：Python 3.9+，仅标准库 + numpy（采样加速，缺省可用）

curl http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" \
    -d '{"messages":[{"role":"user","content":"你好"}],"max_tokens":128,"temperature":0.7,"stream":false}'
```

- 端点：`POST /v1/chat/completions`（ChatML 模板，`stream:true` 走 SSE）、`POST /v1/completions`（裸 prompt）、`GET /v1/models`、`GET /health`（含 active 会话数与吞吐统计）。
- 并发模型（continuous batching）：单调度线程独占引擎，每轮循环 = 接纳排队请求入空槽 → 每个 prefilling 作业推进一个 chunk（`--prefill-chunk`，默认 128，长 prompt 与解码步交错、不再阻塞短请求）→ 活跃会话经 `fvBatchStep` 批量步进；作业完成即 `fvReleaseSession` 释放槽位存储，内存随活跃会话伸缩。HTTP 线程只排队/等各自队列（ctypes 调用期间释放 GIL）。
- 采样：greedy（`temperature:0`）+ temperature/top-k/top-p（np.random 逆 CDF，逐请求 `seed` 可复现）；贪心跨请求确定性已验证。
- 会话槽数 `--sessions` 即 P5 批量宽度；请求超过 `prompt + max_tokens <= ctx` 约束时返回 400。

## 用法（C ABI，宿主嵌入）

```c
#include "fimbulvetr.h"
#include <stdio.h>

int main(void) {
    char err[256];
    FvContext* ctx = fvCreate("export/frostmol-110m-sft-q8_0.gguf", 16, 2048, err, sizeof err);
    if (!ctx) { fprintf(stderr, "load failed: %s\n", err); return 1; }

    int ids[256];
    int n = fvEncode(ctx, "<|im_start|>user\n你好<|im_end|>\n<|im_start|>assistant\n", 1, ids, 256);
    if (n <= 0 || n > 256) { fvDestroy(ctx); return 1; }

    const float* logits = NULL;
    for (int i = 0; i < n; i++) logits = fvForward(ctx, ids[i], i);

    int best = 0;
    for (int i = 1; i < fvVocabSize(ctx); i++) if (logits[i] > logits[best]) best = i;

    char out[256];
    int len = fvDecode(ctx, &best, 1, 1, out, (int)sizeof out);
    if (len > 0) printf("%s\n", out);

    fvReset(ctx);   /* 清空 KV cache，开新会话 */
    fvDestroy(ctx);
    return 0;
}
```

链接方式：include `src/fimbulvetr.h`，链 `fimbulvetr_core.lib`。约定：`fvCreate` 失败返回 `NULL` 并写错误串；logits 指针在下一次 `fvForward` / `fvPrefill` / `fvReset` / `fvDestroy` 前有效；线程数、词表大小用 `fvThreadCount` / `fvVocabSize` 查询，不要写死。

批量与 prefix 复用接口（同一份 ABI）：

- `const float* fvPrefill(ctx, ids, n, startPos)`：批量 prefill，只对最后一个 token 投影 lm_head，返回末位 logits。
- `int fvSetPrefix(ctx, ids, n)`：把 system/persona 等固定前缀跑一次并快照 KV 与 logits；之后每次 `fvReset(ctx)` 回卷到前缀而非清空，新会话只需 prefill 后缀（`fvPrefixLength` 查询前缀长度，`n == 0` 清除前缀）。
- `int fvPast(ctx)` / `const float* fvLogits(ctx)`：当前缓存位置与最近 logits。
- `int fvExpertLoads(ctx, out, cap)` / `int fvExpertCount(ctx)` / `fvClearExpertStats(ctx)`：MoE 逐专家路由计数统计（稠密模型返回全 0）。
- `int fvModelInfo(ctx, &info)`：一次性读取模型元数据快照（调用前须设 `info.structSize = sizeof(info)`；库按 `structSize` 截断写入，后续新增字段对旧宿主安全）；CLI 的 `[load]` 日志与上下文上限检查即来自它。
- `int fvTokenId(ctx, token)` / `int fvIsSpecialId(ctx, id)` / `int fvRawToken(ctx, id, buf, cap)`：词表查询（token 串→id、是否特殊 token、原始词表串；`fvRawToken` 缓冲约定同 `fvDecode`：空结果返回 0，非空且缓冲不足返回负的所需大小）。
- `int fvKernelSelfTest(&simd, &maxErr)`：SIMD vs 标量内核自检（无需模型，`--selftest` 经此调用；容差 `maxAbsDiff < 2e-3`，纯标量主机 `maxErr` 恒为 0）。
- 环境变量：`FIMBULVETR_KV_FP16=1` 启用 fp16 KV cache（约减半缓存读写）；`FIMBULVETR_KV_Q4=1` 启用 Q4_0 块量化 KV cache（约减半 fp16 的存储，见下）；`FIMBULVETR_KV_WINDOW=N` 启用最后 N token 的滑窗注意力（环形缓冲）；三者可经 `fvKvFp16` / `fvKvQ4` / `fvKvWindow` 查询实际生效值。
- 多会话批量解码（并发）：`fvSetSessions(ctx, N)` 分配 N 路独立会话（各自 KV cache / 锁定前缀 / 位置），`fvSelectSession(ctx, i)` 切换上面单会话接口的作用对象，`fvSessionPast(ctx, i)` 查任意会话位置；`fvBatchStep(ctx, sessionIdx, tokenIds, startPos, nB, outLogits, outArgmax)` 把每会话一个 token 放进**一次权重流**批量步进（结果与逐会话顺序 `fvForward` 逐位一致），是并发吞吐的关键入口。CLI 用 `--batch-bench N` 实测两模式的 tok/s 对比。**惰性分配**：池会话的 KV 存储在首次写缓存时才分配（`fvReleaseSession(ctx, i)` 释放指定会话的存储并复位簿记，槽位保留、下次前向惰性重分配）——空闲池内存只随活跃会话伸缩，服务端在作业完成时调用它归还槽位。

## 正确性要点

- 预分词与 `FrostModel/src/tok.py` 训练期分支**同一套规则**（3025 条样例 0 不一致对拍）：`(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`。
- 模型版本号：训练侧导出 GGUF 时写入 `frostmol.version`（当前 `FrostModel-F0.1-114M`）；`gguf.cpp` 对未知 KV 泛化收录、按需查询，新增键对引擎零影响，旧 GGUF 不含该键也正常加载。
- ChatML 模板：自研 SFT 用 ChatML；CLI 按 GGUF 内嵌 `chat_template` 特征组装，`--system` 可覆盖。
- 每头 Q/K RMSNorm（`attn_q_norm` / `attn_k_norm`）：检测到张量即加载；配置声明 `frostmol.attention.qk_norm=1` 而权重缺失时直接报错，不静默算错；`exportGguf.py` 对 `qkNorm=True`（如 300m-deep 预设）写这两个 1D F32 张量与元数据。
- Fimbulvetr MLA 缓存行布局：`[k_nope (nHead·qkNope) | k_pe (ropeDim) | v (nHead·vHeadDim)]`；`attn_kv_a_mqa` 输出 `[c_kv | k_pe]` 先对 `c_kv` 做 RMSNorm，再经 `attn_kv_b` 展开为每头 `[k_nope | v]`；RoPE 只作用于 q/k 的 `rope.dimension_count` 维。规则见 `docs/推理架构定稿.md`，`bench/parity.py` 有同构 numpy 参考。
- MoE：路由 `softmax(全部专家) → top-k → 归一化`（平局取小专家号保证确定性），专家权重为 3D 张量 `[in, out, nExpert]`（按专家分片即普通 2D 矩阵），共享专家固定权重 1 叠加；`leading_dense_block_count` 之前的层走稠密 FFN。
- KV cache：默认 fp32；`FIMBULVETR_KV_FP16=1` 存 fp16（评估注意力的窗口行先反量化到 float 再走同一套点积/加权累加内核）；`FIMBULVETR_KV_Q4=1` 存 Q4_0 块量化（每 32 值一块：fp16 scale `d = amax/7` + 16 字节 4-bit nibble，行长非 32 倍数时尾块补零；与 `FIMBULVETR_KV_FP8`/`FP16` 互斥；数值噪声为 4-bit 量级——tiny 夹具实测 logits maxAbs ≈0.3 vs fp32，长上下文省容量场景专用，启用前建议按模型验证质量）；`FIMBULVETR_KV_WINDOW=N` 用 `slot = pos % N` 环形写入，注意力只读 `[pos-N+1, pos]`，前缀长度需 ≤ 滑窗（`setPrefix` 按 `kvSlots` 全层最小槽数校验）。
- 校验 `token_embd` / `output.weight` 维度；去掉每步多余的 logits 清零。
- Q4_0：`quant.h` / `kernelsAvx2.cpp` 内核 + `exportGguf.py --quant q4_0` 导出均已落地；导出端与 `quant.h` 反量化公式逐位对拍通过（d 取 amax/7 正值约定，值域 [-8,7]）。
- Q4_K：ggml 超块格式（256 值 / 144 字节 = fp16 `d` + fp16 `dmin` + 12 字节 6-bit scale/min + 128 字节 4-bit q；每 32 值一个子块），反量化 `value = d·sc·q − dmin·m`；6-bit 打包与 `ggml` 的 `getScaleMinK4` 一致（j<4 取低 6 位，j≥4 与高 2 位拼合）。导出端 `q4_kBytes`（file_type 14 = Q4_K_S）与引擎标量/AVX2 内核对应；导出器自洽反量化 RMSE 0.0899（同数据 Q4_0 约 0.1312）。

## 性能

**引擎标定**（外部公开 0.5B 权重 Q8_0，**仅标定引擎上限、非自研权重**，i7-12700KF，16 GB，16 线程）：

| 项目 | 优化前（标量 + 条件变量池） | 现在（AVX2 + 自旋池） |
|---|---|---|
| 解码吞吐（每 token 前向） | ≈ 39 tok/s | ≈ 64 tok/s |
| 每 token 延迟 | ≈ 26 ms | ≈ 16 ms |
| 37 token prompt 预填充 | ≈ 0.9 s（逐 token） | ≈ 0.60 s |
| 内核数值自检 | - | AVX2 与标量最大差 4.3e-6 |

每 token 读约 525 MB 权重（24 层 + 151,936×896 的 lm_head，Q8_0），64 tok/s 对应约 33.6 GB/s，已接近双通道内存带宽上限（约 97%），属带宽受限。`--threads` 10~12 略优于 16（64~65 tok/s），默认保持上限 16。

**自研模型预期**（按带宽方程推导，待权重训出后实测替换）：

| 模型 | 每 token 权重字节 | Q8_0 预期 | Q4_0 预期 |
|---|---|---|---|
| 114M（12 层 / 768 / 12 头 / 4 KV / FFN 2560） | ≈ 121 MB | ≈ 220–260 tok/s | ≈ 400–480 tok/s |
| 300M 深瘦（32 层 / 768 / 12 头 / 4 KV / FFN 3072） | ≈ 319 MB | ≈ 105 tok/s | ≈ 180 tok/s |

## 代码结构

| 文件 | 职责 |
|---|---|
| `src/gguf.h/.cpp` | GGUF v3 解析：元数据 KV、张量信息表、数据区定位；权重区优先 mmap 只读映射（失败或 `FIMBULVETR_NO_MMAP=1` 回退整文件读入） |
| `src/quant.h` | Q8_0 / Q4_0 / Q4_K / F16 / F32 标量点积与反量化（fp16→fp32 位运算），`ggmlDotRow` 分派 |
| `src/kernels.h/.cpp` | 运行期 AVX2+FMA+F16C 检测与分派、向量点积/加权累加 |
| `src/kernelsAvx2.cpp` | AVX2 内核：Q8_0 / Q4_0 / Q4_K / F16 / F32 行点积与注意力向量运算（`/arch:AVX2` 单独编译） |
| `src/parallel.h` | 自旋优先的持久线程池：原子任务队列动态分块，主线程参与 |
| `src/tokenizer.h/.cpp` | 字节级 BPE：GPT-2 字节映射、预分词、merge 查表、特殊 token、chat_template |
| `src/model.h/.cpp` | 模型层：按 `general.architecture` 分派 `frostmol`（Embedding / RMSNorm / RoPE / GQA / SwiGLU / lm_head，可选 QK-RMSNorm）与 `fimbulvetr`（MLA + MoE 路由/共享专家/负载统计）；KV cache（fp32/fp16、滑窗环缓、prefix 快照与回卷） |
| `src/fimbulvetr.h/.cpp` | 稳定 C ABI：`FvContext` 生命周期、编码/解码、`fvModelInfo`、词表查询（`fvTokenId`/`fvIsSpecialId`/`fvRawToken`）、`fvForward`/`fvPrefill`/`fvSetPrefix`/`fvReset`、专家负载统计、`fvKernelSelfTest`，不暴露任何 C++ 类型 |
| `src/main.cpp` | CLI 参数解析、ChatML 组装、采样器、流式输出、宽字符入参转 UTF-8、`--ids`/`--dump-logits`；只 include `fimbulvetr.h`，全部引擎调用走 C ABI |
| `bench/bench.py` | 性能回归基准：解析 CLI 计时行，输出 JSON，支持 AVX2/标量 A/B 与基线阈值 |
| `bench/parity.py` | 数值对拍：纯 numpy 参考前向（frostmol/qkNorm、fimbulvetr MLA+MoE、滑窗、fp16 KV）对比引擎 `--dump-logits` |

**自研 114M（Q8_0，i7-12700KF 16 线程，预训练 5k 步中途权重实测）**：

- 解码 ≈ 130-145 tok/s；14 token prompt 冷启动 prefill ≈ 0.13 s
- `--chat` prefix KV 增量：第 3 轮 prefill 113 tok 全量 0.63 s → 增量 18 tok 0.11 s（约 5.7x，随历史变长继续拉大）；`FIMBULVETR_NO_PREFIX_KV=1` 可关掉复用做 A/B，输出逐字一致
- Q4_0（62.9MB vs Q8_0 117MB）：解码约 151 tok/s（较 Q8_0 的 137 tok/s 提升，带宽减半所致）
- Q4_K（62.9MB，与 Q4_0 同尺寸，额外 6-bit scale/min 精度）：同轮 64 token 实测解码约 140–175 tok/s（Q4_0 约 185–200、Q8_0 约 82–93，短序列测量有波动）；每块多一轮 `d·sc·q − dmin·m` FMA，略慢于 Q4_0
- mmap 加载：117MB Q8_0 加载 0.12–0.14s → 0.02–0.03s（不再整文件拷进堆，页按需缺页带入并由 OS 页缓存共享，收益随权重规模放大）；`FIMBULVETR_NO_MMAP=1` 回退整文件读入做 A/B，`[load]` 日志 `via=mmap|read` 可确认实际路径
- 工程化：`/W4` 零警告；ASan（Debug）下宿主自验 + 内核自检 + 多轮对话全绿；`host_selftest` 纯 C 宿主覆盖全 ABI（fvCreate/Encode 两段式/Forward 生成环/Decode 两段式/fvModelInfo/词表查询/fvKernelSelfTest/Reset 确定性重放/错误路径/Destroy）；CLI（`main.cpp`）只 include `fimbulvetr.h`，与宿主走同一 C ABI

## 限制

- 架构：`frostmol`（稠密 GQA + RoPE + SwiGLU，可选 per-head Q/K RMSNorm）与 `fimbulvetr`（MLA + MoE）均从 GGUF 元数据读取形状；`fimbulvetr` 目前仅用 tiny 夹具与 numpy 参考验证，尚未有自训 MLA 权重，MoE 的 dense vs MoE 训练 A/B 未做。
- 量化：权重格式支持 F32 / F16 / Q8_0 / Q4_0 / Q4_K；其余 K-quant（Q5_K / Q6_K 等）未实现。`fimbulvetr` 夹具因小维度不满足块对齐只用 F32/F16，引擎本身对两种架构使用同一套量化行内核。
- prefill 为逐 token body 前向（不做批量 GEMM）；`--chat` 已支持 prefix KV 逐轮增量，`-p` 单轮每次冷启动；无 GPU 后端。

## 里程碑

P0（边界拆分 + C ABI）→ P1（prefix KV cache、批量 prefill、Q4_0 / Q4_K 导出、`/W4` + ASan、C ABI 宿主自验、CI + 性能回归基准 ✅全部落地）→ P2（`fimbulvetr`/MLA + MoE 前向与负载统计 🟢、数值对拍与 tiny 夹具 ✅；剩余：自训 MLA 权重、dense vs MoE 460M 训练 A/B、MTP / Muon 可选项）→ P5（多会话批量解码：`fvSetSessions`/`fvSelectSession`/`fvBatchStep`，N 路独立会话单权重流步进、与顺序前向逐位一致 ✅2027-01-02），详见 [`docs/推理架构定稿.md`](docs/推理架构定稿.md) 与 [`docs/推理架构升级路线.md`](docs/推理架构升级路线.md)。

## 许可证

- 引擎代码：[Apache License 2.0](../LICENSE)
- 模型权重与分词器（`frostmol-*.gguf`）：[FrostMol 模型许可协议](../MODEL_LICENSE.md)

Copyright 2026 Tsukikage-Studio / JingYiZhang
