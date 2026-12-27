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
| Q8_0 / Q4_0 / F16 / F32 scalar + AVX2 kernels, runtime CPUID dispatch | 🟢 Working (`--selftest`: max AVX2 vs scalar diff 4.3e-6) |
| `fimbulvetr_core` static library split + pure C ABI `fimbulvetr.h` | 🟡 Library built with Release; C ABI host-embedding self-test pending |
| In-house 114M end-to-end (train → export → inference) | 🟡 Training side ready: 32k BPE tokenizer trained, 0.96B tokens (3 shards, expandable to 8 ≈ 2.2B); pretraining pending. Export writes `frostmol.version=FrostModel-F0.1-114M` |
| Prefix KV cache / batched prefill / Q4_0 exporter | 🔴 Planned for P1 |

## Build

```bash
cmake -G "Visual Studio 17 2022" -A x64 -B build
cmake --build build --config Release
```

Artifacts: `build/Release/fimbulvetr.exe` (CLI) and `build/Release/fimbulvetr_core.lib` (static library).

All engine logic lives in `fimbulvetr_core`; the stable external boundary is the pure C ABI header `src/fimbulvetr.h`. The CLI is just one caller of it. AVX2 kernels are a separate translation unit (`/arch:AVX2`), dispatched at runtime via CPUID + XGETBV and falling back to scalar when unsupported; set `FIMBULVETR_NO_AVX2=1` to force scalar for A/B comparison.

For architecture conventions, language boundaries, and P0/P1/P2 milestones, see [`docs/推理架构定稿.en.md`](docs/推理架构定稿.en.md).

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
| `--selftest` | SIMD vs scalar kernel numerical comparison | off |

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

Linking: include `src/fimbulvetr.h`, link `fimbulvetr_core.lib`. Contract: `fvCreate` returns `NULL` and writes an error string on failure; the logits pointer is valid until the next `fvForward` / `fvReset` / `fvDestroy`; query thread count and vocab size via `fvThreadCount` / `fvVocabSize` rather than hardcoding.

## Correctness Notes

- Pre-tokenization follows the **same rules** as the training-side branches in `FrostModel/src/tok.py` (0 mismatches on 3,025 comparison samples): `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`.
- Model version: the training side writes `frostmol.version` into the GGUF on export (currently `FrostModel-F0.1-114M`); `gguf.cpp` collects unknown KV generically and queries on demand, so new keys have zero impact on the engine and old GGUFs without this key load fine.
- ChatML template: in-house SFT uses ChatML; the CLI assembles it from the GGUF's embedded `chat_template` feature, and `--system` can override it.
- Per-head Q/K RMSNorm (`attn_q_norm` / `attn_k_norm`): loaded when the tensors are detected; if the configuration declares a need but the weights are missing, the engine errors out instead of silently computing wrong results.
- Validates `token_embd` / `output.weight` dimensions; removes redundant per-step logits zeroing.
- Q4_0: kernels are implemented in `quant.h` / `kernelsAvx2.cpp` and self-tested; `exportGguf.py` currently exports only `f32 / f16 / q8_0`, Q4_0 export is pending for P1.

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

## Code Structure

| File | Responsibility |
|---|---|
| `src/gguf.h/.cpp` | GGUF v3 parsing: metadata KV, tensor info table, data section location |
| `src/quant.h` | Q8_0 / Q4_0 / F16 / F32 scalar dot products and dequantization (fp16→fp32 bit ops); `ggmlDotRow` dispatch |
| `src/kernels.h/.cpp` | Runtime AVX2+FMA+F16C detection and dispatch, vector dot products / weighted accumulation |
| `src/kernelsAvx2.cpp` | AVX2 kernels: Q8_0 / Q4_0 / F16 / F32 row dot products and attention vector ops (compiled separately with `/arch:AVX2`) |
| `src/parallel.h` | Spin-first persistent thread pool: atomic task queue with dynamic chunking; main thread participates |
| `src/tokenizer.h/.cpp` | Byte-level BPE: GPT-2 byte mapping, pre-tokenization, merge lookup, special tokens, chat_template |
| `src/model.h/.cpp` | Forward pass: Embedding / RMSNorm / RoPE (precomputed cos/sin table) / GQA Attention / KV cache / SwiGLU / lm_head; optional QK-RMSNorm |
| `src/fimbulvetr.h/.cpp` | Stable C ABI: `FvContext` lifecycle, encode/decode, forward logits; exposes no C++ types |
| `src/main.cpp` | CLI argument parsing, ChatML assembly, sampler, streaming output, wide-char input to UTF-8, kernel self-test |

## Limitations

- Architecture: dense Transformer (GQA + RoPE + SwiGLU), optional per-head Q/K RMSNorm; shapes and scale parameters are all read from GGUF metadata.
- Quantization: weight formats supported are F32 / F16 / Q8_0 / Q4_0 only; no K-quant (block sizes for Q4_K etc. are registered but have no dot-product kernels).
- No batched prefill (prompt runs token-by-token); no prefix KV cache; no GPU backend.
- `main.cpp` still calls the internal model class directly and has not yet been switched to `fimbulvetr.h` (to be handled together in P1).

## Milestones

P0 (boundary split + C ABI) → P1 (prefix KV cache, batched prefill, Q4_0 export, `/W4` + ASan) → P2 (`deepseek2`/MLA, MoE comparison); see [`docs/推理架构定稿.en.md`](docs/推理架构定稿.en.md) for details.

## License

- Engine code: [Apache License 2.0](../LICENSE)
- Model weights and tokenizer (`frostmol-*.gguf`): [FrostMol Model License](../MODEL_LICENSE.en.md)

Copyright 2026 Tsukikage-Studio / Baiye (frost-zjy)
