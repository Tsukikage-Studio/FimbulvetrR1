# Fimbulvetr

[简体中文](README.md) | English

> Named after Norse mythology's **Fimbulvetr**: the great winter that freezes the world before Ragnarök. `fimbulvetr.exe` may be abbreviated to `fimbul`.

An in-house local CPU inference engine for the FrostMol LLM (pure C++20, zero third-party dependencies).

- **Model**: `FrostModel/` pretraining + SFT → `exportGguf.py` exports GGUF → loaded by this engine. Weights / tokenizer / data / evaluation are all in-house. Current tech version **FrostModel-F0.1-114M** (stored as GGUF metadata key `frostmol.version`; training-side details in [`../FrostModel/README.en.md`](../FrostModel/README.en.md)).
- **Engine**: implemented from scratch, no external inference framework; model architecture declaration comes entirely from GGUF metadata.

## Status

| Item | Status |
|---|---|
| GGUF v3 parsing, dense Transformer forward (GQA + RoPE + KV cache + SwiGLU + QK-RMSNorm) | 🟢 Working |
| Q8_0 / Q4_0 / Q4_K / F16 / F32 scalar + AVX2 kernels, runtime CPUID dispatch | 🟢 Working (`--selftest`: max AVX2 vs scalar diff 4.3e-6, Q4_K super-block 256 values / 144 bytes included) |
| `fimbulvetr_core` static library split + pure C ABI `fimbulvetr.h` | 🟢 Library built with Release; `examples/hostSelftest.c` pure-C host self-test PASS (full ABI + deterministic replay, Q8_0/Q4_0/Q4_K quantization) |
| In-house 114M end-to-end (train → export → inference) | 🟡 Training side ready: 32k BPE tokenizer trained, 0.96B tokens (3 shards, expandable to 8 ≈ 2.2B); pretraining pending. Export writes `frostmol.version=FrostModel-F0.1-114M` |
| Batched prefill (lm_head once per prompt) + prefix KV cache (`--chat` incremental turns) | 🟢 Working (A/B output byte-identical) |
| Q4_0 exporter (`exportGguf.py --quant q4_0`, bit-exact match against `quant.h`) | 🟢 Working |
| Q4_K exporter (`exportGguf.py --quant q4_k`, ggml Q4_K_S, file_type 14) | 🟢 Working (~63MB; scalar/AVX2 self-test passes, exported model loads and generates) |
| mmap read-only weight loading (no whole-file copy, demand paging, shared page cache) | 🟢 Working (`FIMBULVETR_NO_MMAP=1` falls back to whole-file read; A/B output identical) |
| Performance regression benchmark (`bench/bench.py` + `bench/baseline.json`) and GitHub Actions CI | 🟢 Working (tiny fixture Q8_0 4 threads ≈366 tok/s, AVX2/scalar ≈1.97×; CI build + kernel/host self-tests + benchmark) |
| KV cache capabilities: C ABI `fvPrefill` / `fvSetPrefix` / `fvLogits` / `fvPast`; optional fp16 KV cache; sliding-window ring buffer | 🟢 Working (`host_selftest` checks prefix reuse and logits vs full prefill diff <1e-4; `FIMBULVETR_KV_FP16=1` / `FIMBULVETR_KV_WINDOW=N` pass numpy parity) |
| Architecture dispatch: `general.architecture` → `frostmol` (dense) / `fimbulvetr` (MLA + MoE) | 🟢 Working (`fimbulvetr` loads `attn_q_a/q_a_norm/q_b`, `attn_kv_a_mqa/kv_a_norm/kv_b`, `ffn_gate_inp`, `ffn_*_exps`, `ffn_*_shexp`; tiny fixture logits vs numpy reference max diff ~1e-7) |
| MoE: fine-grained top-k routing (softmax → top-k → renormalize) + shared experts + per-expert load statistics (`fvExpertLoads`) | 🟢 Working (`host_selftest` verifies per-layer load sum matches token count; cleared on `fvReset`) |
| Numerical parity script `bench/parity.py` (engine logits vs pure numpy reference) | 🟢 Working (frostmol QK-Norm / fimbulvetr normal, sliding window, fp16 KV all PASS; wired into CI) |

## Build

Linux / macOS (bash / zsh; g++/clang++ on Linux, Xcode Command Line Tools on macOS; AVX2 on x86_64, scalar-only on 32-bit x86, non-x86 hosts such as Apple Silicon, and macOS universal binaries):

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

Windows (VS 2022 x64; identical in CMD and PowerShell):

```bat
cmake -G "Visual Studio 17 2022" -A x64 -S . -B build
cmake --build build --config Release
```

Artifacts: Linux/macOS produce `build/fimbulvetr`, `build/host_selftest`, `build/libfimbulvetr_core.a`; Windows produces `build\Release\fimbulvetr.exe`, `build\Release\host_selftest.exe`, `build\Release\fimbulvetr_core.lib`.

All engine logic lives in `fimbulvetr_core`; the stable external boundary is the pure C ABI header `src/fimbulvetr.h`. The CLI is just one caller of it. AVX2 kernels are a separate translation unit (`/arch:AVX2`), dispatched at runtime via CPUID + XGETBV and falling back to scalar when unsupported; set `FIMBULVETR_NO_AVX2=1` to force scalar for A/B comparison.

For architecture conventions, language boundaries, and P0/P1/P2 milestones, see [`docs/推理架构定稿.en.md`](docs/推理架构定稿.en.md).

## Performance Regression Benchmark (CI)

`FrostModel/makeTestGguf.py` generates a deterministic tiny GGUF (12 layers / d=512 / FFN 1536 / ctx 320 / byte-level vocab, ~38MB Q8_0) so loading, every quantization kernel, and the forward pass are covered without real weights; `bench/bench.py` parses the CLI's `[load]` / `[gen]` timing lines, emits JSON, and checks regressions:

```bash
# Linux / macOS (bash / zsh; needs numpy, `python3 -m pip install numpy` if missing)
python3 ../FrostModel/makeTestGguf.py --out ../bench-fixtures/tiny-q8_0.gguf --quant q8_0
python3 bench/bench.py --exe build/fimbulvetr --model ../bench-fixtures/tiny-q8_0.gguf \
    --max-tokens 256 --threads 4 --baseline bench/baseline.json
```

```bat
REM Windows CMD (use the venv interpreter if bare python is the Store stub)
..\FrostModel\.venv\Scripts\python.exe ..\FrostModel\makeTestGguf.py --out ..\bench-fixtures\tiny-q8_0.gguf --quant q8_0
..\FrostModel\.venv\Scripts\python.exe bench\bench.py --exe build\Release\fimbulvetr.exe --model ..\bench-fixtures\tiny-q8_0.gguf --max-tokens 256 --threads 4 --baseline bench\baseline.json
```

```powershell
# Windows PowerShell (PS 5.1 has no &&, run line by line; use the venv interpreter if bare python is the Store stub)
& ..\FrostModel\.venv\Scripts\python.exe ..\FrostModel\makeTestGguf.py --out ..\bench-fixtures\tiny-q8_0.gguf --quant q8_0
& ..\FrostModel\.venv\Scripts\python.exe bench\bench.py --exe build\Release\fimbulvetr.exe --model ..\bench-fixtures\tiny-q8_0.gguf --max-tokens 256 --threads 4 --baseline bench\baseline.json
```

> On Windows, a bare `python` on PATH may resolve to the Microsoft Store alias stub (no output, exit code 49); use the project venv interpreter `..\FrostModel\.venv\Scripts\python.exe` (or `py -3.9`) explicitly. On Linux/macOS use `python3` or the project venv `../FrostModel/.venv/bin/python`. Full four-step self-verification commands (Linux/macOS, Windows CMD, Windows PowerShell) are in [`docs/推理架构定稿.en.md`](docs/推理架构定稿.en.md) §7.

- Machine-independent checks: `--min-decode-tok-s` absolute floor; `--min-avx2-speedup` compares the same model with `FIMBULVETR_NO_AVX2=1` (skipped on scalar-only hosts)
- Same-machine regression: `--baseline bench/baseline.json` compares decode / prefill within `tolerancePct`; reference machine (i7-12700KF 4 threads, median of 7): decode ≈366 tok/s, prefill ≈400 tok/s, AVX2/scalar ≈1.97×, tolerance 30%
- Refresh baseline: add `--save-baseline bench/baseline.json`
- CI (`.github/workflows/ci.yml`): full Ubuntu + Windows builds and tests, plus a lightweight macOS job (`macos-15-intel`: Apple Clang x86_64 build + `--selftest` + `host_selftest`) and a scalar-only compile check on Ubuntu with `FIMBULVETR_X86=0` (covering the non-x86 preprocessor branch); the full jobs run `--selftest` (AVX2 / forced scalar), `host_selftest` (Q8_0 / Q4_K / Fimbulvetr / fp16 KV), numerical parity (`bench/parity.py`: QK-Norm / fimbulvetr MLA+MoE / sliding window / fp16 KV), tiny benchmark thresholds (≥30 tok/s, AVX2 ≥1.15×), and benchmark JSON artifact upload

## Usage (CLI)

```bash
# Single turn (assembled per the chat_template embedded in the GGUF; ChatML for the in-house model)
fimbulvetr.exe -m export\frostmol-110m-sft-q8_0.gguf -p "Hello" -n 128 --temp 0.7

# Custom system prompt
fimbulvetr.exe -m <model.gguf> -p "Hello" --system "You are a helpful assistant."

# Greedy decoding (deterministic)
fimbulvetr.exe -m <model.gguf> -p "Hello" --temp 0

# Tokenize + round-trip check only
fimbulvetr.exe -m <model.gguf> --tokenize -p "Hello, world"

# Raw completion (no chat template)
fimbulvetr.exe -m <model.gguf> -p "Once upon a time" --raw

# Kernel numerical self-test (AVX2 vs scalar; no model needed)
fimbulvetr.exe --selftest

# Direct token-id input with last-position logits dump (parity / debugging)
fimbulvetr.exe -m <model.gguf> --ids 1,2,3,4 --dump-logits
```

| Argument | Description | Default |
|---|---|---|
| `-m, --model` | GGUF model path | required |
| `-p, --prompt` | Prompt text | - |
| `-n, --max-tokens` | Max tokens to generate | 128 |
| `--temp` | Sampling temperature; 0 = greedy | 0.7 |
| `--top-k` / `--top-p` | Truncated sampling | 40 / 0.9 |
| `--threads` | CPU threads | hardware concurrency (max 16) |
| `--ctx` | Max context length | 2048 |
| `--seed` | Random seed | 42 |
| `--raw` | Skip ChatML template | off |
| `--system` | Override ChatML system prompt | template default |
| `--tokenize` | Tokenizer debug | off |
| `--ids` | Comma-separated token ids (skip tokenizer, raw id input) | - |
| `--dump-logits` | Print last-position logits (use with `--ids` for parity) | off |
| `--selftest` | SIMD vs scalar kernel numerical comparison | off |

## Usage (OpenAI-compatible server, roadmap stages 2/3)

```bash
cmake --build build --config Release --target fimbulvetr_shared   # emits fimbulvetr.dll
python server/server.py --dll build/Release/fimbulvetr.dll \
    --model export/frostmol-110m-sft-q8_0.gguf --sessions 8 --port 8080
# Requires Python 3.9+, stdlib only + numpy (faster sampling; optional)

curl http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" \
    -d '{"messages":[{"role":"user","content":"hello"}],"max_tokens":128,"temperature":0.7,"stream":false}'
```

- Endpoints: `POST /v1/chat/completions` (ChatML template, `stream:true` = SSE), `POST /v1/completions` (raw prompt), `GET /v1/models`, `GET /health` (active sessions + throughput stats).
- Concurrency model (continuous batching): a single scheduler thread owns the engine. Each loop pass admits queued requests into free slots, advances every still-prefilling job by ONE chunk (`--prefill-chunk`, default 128 — long prompts interleave with decode steps instead of head-of-line blocking short ones), then steps the active sessions together via `fvBatchStep`. Finished jobs call `fvReleaseSession`, so slot memory scales with ACTIVE sessions. HTTP threads only queue and wait on per-job output queues (ctypes releases the GIL inside C calls).
- Sampling: greedy (`temperature:0`) + temperature/top-k/top-p (inverse-CDF with per-request `seed` reproducibility); greedy determinism across requests verified.
- `--sessions` is the P5 batch width; requests violating `prompt + max_tokens <= ctx` return 400.

## Usage (C ABI, host embedding)

```c
#include "fimbulvetr.h"
#include <stdio.h>

int main(void) {
    char err[256];
    FvContext* ctx = fvCreate("export/frostmol-110m-sft-q8_0.gguf", 16, 2048, err, sizeof err);
    if (!ctx) { fprintf(stderr, "load failed: %s\n", err); return 1; }

    int ids[256];
    int n = fvEncode(ctx, "<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n", 1, ids, 256);
    if (n <= 0 || n > 256) { fvDestroy(ctx); return 1; }

    const float* logits = NULL;
    for (int i = 0; i < n; i++) logits = fvForward(ctx, ids[i], i);

    int best = 0;
    for (int i = 1; i < fvVocabSize(ctx); i++) if (logits[i] > logits[best]) best = i;

    char out[256];
    int len = fvDecode(ctx, &best, 1, 1, out, (int)sizeof out);
    if (len > 0) printf("%s\n", out);

    fvReset(ctx);   /* clear KV cache to start a new session */
    fvDestroy(ctx);
    return 0;
}
```

Linking: include `src/fimbulvetr.h`, link `fimbulvetr_core.lib`. Contract: `fvCreate` returns `NULL` and writes an error string on failure; the logits pointer is valid until the next `fvForward` / `fvPrefill` / `fvReset` / `fvDestroy`; query thread count and vocab size via `fvThreadCount` / `fvVocabSize` rather than hardcoding.

Batch and prefix-reuse entry points (same ABI):

- `const float* fvPrefill(ctx, ids, n, startPos)`: batch prefill; projects lm_head only for the last token and returns its logits.
- `int fvSetPrefix(ctx, ids, n)`: runs a fixed prefix (system prompt / persona) once and snapshots its KV rows + logits; every following `fvReset(ctx)` rewinds to the prefix instead of clearing, so new sessions only prefill the suffix (`fvPrefixLength` queries it; `n == 0` clears it).
- `int fvPast(ctx)` / `const float* fvLogits(ctx)`: current cache position and most recent logits.
- `int fvExpertLoads(ctx, out, cap)` / `int fvExpertCount(ctx)` / `fvClearExpertStats(ctx)`: MoE per-expert routed-token counters (all zeros for dense models).
- `int fvModelInfo(ctx, &info)`: one-shot read-only metadata snapshot (the caller MUST set `info.structSize = sizeof(info)`; the library writes only fields that fit inside `structSize`, so newer fields stay safe for older hosts); the CLI `[load]` log and context-limit checks read from it.
- `int fvTokenId(ctx, token)` / `int fvIsSpecialId(ctx, id)` / `int fvRawToken(ctx, id, buf, cap)`: vocabulary queries (token string -> id, special-token check, raw vocabulary string; `fvRawToken` follows the `fvDecode` convention: empty result returns 0, non-empty with a short buffer returns the negative required size).
- `int fvKernelSelfTest(&simd, &maxErr)`: SIMD vs scalar kernel self-test (no model needed; `--selftest` calls it; tolerance `maxAbsDiff < 2e-3`, always 0 on scalar-only hosts).
- Environment switches: `FIMBULVETR_KV_FP16=1` enables fp16 KV cache (roughly halves cache traffic); `FIMBULVETR_KV_Q4=1` enables Q4_0 block-quantized KV cache (halves fp16 storage, see below); `FIMBULVETR_KV_WINDOW=N` enables sliding-window attention over the last N tokens (ring buffer); query the active settings via `fvKvFp16` / `fvKvQ4` / `fvKvWindow`.
- Multi-session batch decode (concurrency): `fvSetSessions(ctx, N)` allocates N independent sessions (each with its own KV cache / locked prefix / position counter), `fvSelectSession(ctx, i)` retargets the single-session API above, `fvSessionPast(ctx, i)` queries any session's position; `fvBatchStep(ctx, sessionIdx, tokenIds, startPos, nB, outLogits, outArgmax)` steps one token per session through a SINGLE weight pass (bit-identical to sequential per-session `fvForward` calls) — the key entry point for concurrent throughput. Use `--batch-bench N` to measure batched vs sequential tok/s. **Lazy allocation**: pool sessions allocate their KV rows on first cache write; `fvReleaseSession(ctx, i)` frees one session's storage and resets its bookkeeping (the slot stays valid and lazily reallocates), so an idle pool's memory scales with ACTIVE sessions — the server calls it to return slots when jobs finish.

## Correctness Notes

- Pre-tokenization follows the **same rules** as the training-side branches in `FrostModel/src/tok.py` (0 mismatches on 3,025 comparison samples): `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`.
- Model version: the training side writes `frostmol.version` into the GGUF on export (currently `FrostModel-F0.1-114M`); `gguf.cpp` collects unknown KV generically and queries on demand, so new keys have zero impact on the engine and old GGUFs without this key load fine.
- ChatML template: in-house SFT uses ChatML; the CLI assembles it from the GGUF's embedded `chat_template` feature, and `--system` can override it.
- Per-head Q/K RMSNorm (`attn_q_norm` / `attn_k_norm`): loaded when the tensors are detected; when the configuration declares `frostmol.attention.qk_norm=1` but the weights are missing, the engine errors out instead of silently computing wrong results; `exportGguf.py` writes both 1D F32 tensors plus that metadata for `qkNorm=True` checkpoints (e.g. the 300m-deep preset).
- Fimbulvetr MLA cache row layout: `[k_nope (nHead·qkNope) | k_pe (ropeDim) | v (nHead·vHeadDim)]`; `attn_kv_a_mqa` emits `[c_kv | k_pe]`, `c_kv` is RMSNormed then expanded by `attn_kv_b` into per-head `[k_nope | v]`; RoPE only rotates the `rope.dimension_count` dims of q/k. Rules live in `docs/推理架构定稿.en.md`; `bench/parity.py` contains an isomorphic numpy reference.
- MoE: router `softmax(all experts) → top-k → renormalize` (ties broken by lower expert index for determinism); expert weights are 3D tensors `[in, out, nExpert]` whose slices are ordinary 2D matrices; shared experts add with weight 1; layers before `leading_dense_block_count` use the dense FFN.
- KV cache: fp32 by default; `FIMBULVETR_KV_FP16=1` stores fp16 (attention decodes the window rows to float first and reuses the same dot / weighted-sum kernels); `FIMBULVETR_KV_Q4=1` stores Q4_0 block quantization (per 32 values: fp16 scale `d = amax/7` + 16 bytes of 4-bit nibbles, tail block zero-padded when the row length is not a multiple of 32; mutually exclusive with `FIMBULVETR_KV_FP8`/`FP16`; numeric noise is 4-bit magnitude — tiny fixture logits maxAbs ≈0.3 vs fp32, meant for capacity-critical long-context use, validate quality per model before enabling); `FIMBULVETR_KV_WINDOW=N` writes with `slot = pos % N` and attends only to `[pos-N+1, pos]` (prefix length must fit `kvSlots`, the minimum slot count across layers).
- Validates `token_embd` / `output.weight` dimensions; removes redundant per-step logits zeroing.
- Q4_0: kernels (`quant.h` / `kernelsAvx2.cpp`) and export (`exportGguf.py --quant q4_0`) are both in place; exporter and `quant.h` dequant formula are bit-exact (positive `d = amax/7` convention, range [-8,7]).
- Q4_K: ggml super-block layout (256 values / 144 bytes = fp16 `d` + fp16 `dmin` + 12 bytes of 6-bit scale/min + 128 bytes of 4-bit q; one sub-block per 32 values), dequant `value = d·sc·q − dmin·m`; 6-bit packing follows ggml's `getScaleMinK4` (j<4 takes the low 6 bits, j≥4 combines with the high 2 bits). Exporter `q4_kBytes` (file_type 14 = Q4_K_S) matches the engine scalar/AVX2 kernels; exporter self-consistent dequant RMSE 0.0899 (Q4_0 on the same data ≈ 0.1312).

## Performance

**Engine calibration** (external public 0.5B weights, Q8_0, **calibrating the engine ceiling only — not in-house weights**, i7-12700KF, 16 GB, 16 threads):

| Item | Before (scalar + condition-variable pool) | Now (AVX2 + spin pool) |
|---|---|---|
| Decode throughput (forward per token) | ≈ 39 tok/s | ≈ 64 tok/s |
| Per-token latency | ≈ 26 ms | ≈ 16 ms |
| 37-token prompt prefill | ≈ 0.9 s (token by token) | ≈ 0.60 s |
| Kernel numerical self-test | - | max AVX2 vs scalar diff 4.3e-6 |

Each token reads about 525 MB of weights (24 layers + 151,936×896 lm_head, Q8_0); 64 tok/s corresponds to ≈ 33.6 GB/s, already close to the dual-channel memory bandwidth ceiling (≈ 97%), i.e. bandwidth-bound. `--threads` 10–12 is slightly better than 16 (64–65 tok/s); the default stays at the cap of 16.

**In-house model projections** (derived from the bandwidth equation; to be replaced by real measurements once weights are trained):

| Model | Weight bytes per token | Q8_0 projected | Q4_0 projected |
|---|---|---|---|
| 114M (12 layers / 768 / 12 heads / 4 KV / FFN 2560) | ≈ 121 MB | ≈ 220–260 tok/s | ≈ 400–480 tok/s |
| 300M deep-slim (32 layers / 768 / 12 heads / 4 KV / FFN 3072) | ≈ 319 MB | ≈ 105 tok/s | ≈ 180 tok/s |

**In-house 114M (Q8_0, i7-12700KF, 16 threads, mid-training 5k-step weights)**:

- Decode ≈ 130-145 tok/s; 14-token cold-start prompt prefill ≈ 0.13 s
- `--chat` prefix KV increment: turn 3 prefill 113 tok full 0.63 s → incremental 18 tok 0.11 s (≈ 5.7×, grows with history); `FIMBULVETR_NO_PREFIX_KV=1` disables reuse for A/B, output byte-identical
- Q4_0 (62.9MB vs Q8_0 117MB): decode ≈ 151 tok/s (vs 137 tok/s Q8_0, from halved bandwidth)
- Q4_K (62.9MB, same size as Q4_0, extra 6-bit scale/min precision): same-session 64-token decode ≈ 140–175 tok/s (Q4_0 ≈ 185–200, Q8_0 ≈ 82–93; short runs fluctuate); one extra `d·sc·q − dmin·m` FMA per block makes it slightly slower than Q4_0
- mmap loading: 117MB Q8_0 load 0.12–0.14s → 0.02–0.03s (no whole-file heap copy; pages faulted in on demand and shared through the OS page cache, benefit grows with weight size); `FIMBULVETR_NO_MMAP=1` forces whole-file read for A/B, `[load]` log `via=mmap|read` shows the path taken
- Engineering: `/W4` zero warnings; ASan (Debug) all green for host self-test + kernel self-test + multi-turn chat; `host_selftest` pure-C host covers the full ABI (fvCreate / two-pass Encode / Forward generation loop / two-pass Decode / fvModelInfo / vocabulary queries / fvKernelSelfTest / Reset deterministic replay / error path / Destroy); the CLI (`main.cpp`) only includes `fimbulvetr.h` and uses the same C ABI as any host

## Limitations

- Architecture: `frostmol` (dense GQA + RoPE + SwiGLU, optional per-head Q/K RMSNorm) and `fimbulvetr` (MLA + MoE); shapes come from GGUF metadata. `fimbulvetr` is verified with tiny fixtures and the numpy reference only — no self-trained MLA weights yet, and the dense vs MoE training A/B has not been run.
- Quantization: weight formats supported are F32 / F16 / Q8_0 / Q4_0 / Q4_K; other K-quant variants (Q5_K / Q6_K etc.) are not implemented. The `fimbulvetr` fixture uses F32/F16 only because its tiny dims are not block-aligned; the engine uses the same quantized row kernels for both architectures.
- Prefill runs the transformer body token by token (no batched GEMM); `--chat` does incremental prefix KV per turn, single-shot `-p` always cold-starts; no GPU backend.

## Milestones

P0 (boundary split + C ABI) → P1 (prefix KV cache, batched prefill, Q4_0 / Q4_K export, `/W4` + ASan, C ABI host self-test, CI + performance regression benchmark ✅ all done) → P2 (`fimbulvetr`/MLA + MoE forward and load statistics 🟢, numerical parity and tiny fixtures ✅; remaining: self-trained MLA weights, 460M dense vs MoE training A/B, optional MTP / Muon); see [`docs/推理架构定稿.en.md`](docs/推理架构定稿.en.md) for details.

## Code Structure

| File | Responsibility |
|---|---|
| `src/gguf.h/.cpp` | GGUF v3 parsing: metadata KV, tensor info table, data section location; mmap read-only mapping of the weight area (falls back to whole-file read on failure or `FIMBULVETR_NO_MMAP=1`) |
| `src/quant.h` | Q8_0 / Q4_0 / Q4_K / F16 / F32 scalar dot products and dequantization (fp16→fp32 bit ops); `ggmlDotRow` dispatch |
| `src/kernels.h/.cpp` | Runtime AVX2+FMA+F16C detection and dispatch, vector dot products / weighted accumulation |
| `src/kernelsAvx2.cpp` | AVX2 kernels: Q8_0 / Q4_0 / Q4_K / F16 / F32 row dot products and attention vector ops (compiled separately with `/arch:AVX2`) |
| `src/parallel.h` | Spin-first persistent thread pool: atomic task queue with dynamic chunking; main thread participates |
| `src/tokenizer.h/.cpp` | Byte-level BPE: GPT-2 byte mapping, pre-tokenization, merge lookup, special tokens, chat_template |
| `src/model.h/.cpp` | Model layer: dispatches on `general.architecture` to `frostmol` (Embedding / RMSNorm / RoPE / GQA / SwiGLU / lm_head, optional QK-RMSNorm) or `fimbulvetr` (MLA + MoE routing / shared experts / load statistics); KV cache (fp32/fp16, sliding-window ring buffer, prefix snapshot and rewind) |
| `src/fimbulvetr.h/.cpp` | Stable C ABI: `FvContext` lifecycle, encode/decode, `fvModelInfo`, vocabulary queries (`fvTokenId`/`fvIsSpecialId`/`fvRawToken`), `fvForward`/`fvPrefill`/`fvSetPrefix`/`fvReset`, expert load statistics, `fvKernelSelfTest`; exposes no C++ types |
| `src/main.cpp` | CLI argument parsing, ChatML assembly, sampler, streaming output, wide-char input to UTF-8, `--ids`/`--dump-logits`; only includes `fimbulvetr.h` and calls the engine exclusively through the C ABI |
| `bench/bench.py` | Performance regression benchmark: parses CLI timing lines, emits JSON, supports AVX2/scalar A/B and baseline thresholds |
| `bench/parity.py` | Numerical parity: pure numpy reference forward (frostmol/qkNorm, fimbulvetr MLA+MoE, sliding window, fp16 KV) vs engine `--dump-logits` |

## License

- Engine code: [Apache License 2.0](../LICENSE)
- Model weights and tokenizer (`frostmol-*.gguf`): [FrostMol Model License](../MODEL_LICENSE.en.md)

Copyright 2026 Tsukikage-Studio / JingYiZhang
