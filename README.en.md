# Fimbulvetr

[简体中文](README.md) | English

> Named after Norse mythology's **Fimbulvetr**: the great winter that freezes the world before Ragnarök.
> The persona name **Shimotsuki (霜月)** is the default display name of the AI in CLI chat mode, overridable via `--name`.

> **Positioning**: the open-source edition serves research, teaching, and end-to-end technical proof; enterprise capabilities, hosted APIs, and commercial weights are licensed separately (see [MODEL_LICENSE.en.md](MODEL_LICENSE.en.md)).

**FrostMol-110M full-stack in-house LLM**: tokenizer → pretraining → SFT → DPO alignment → GGUF export → local CPU inference, all implemented inside the project with zero external inference framework dependencies.

## Repository Layout

| Directory | Contents |
|---|---|
| [`Fimbulvetr/`](Fimbulvetr/README.en.md) | Local CPU inference engine (pure C++20, zero third-party dependencies). GGUF v3 parsing, Q8_0/Q4_0/Q4_K/F16/F32 quantization, AVX2 + scalar dual kernels, GQA + RoPE + KV cache (fp32/fp16, sliding window, prefix reuse), QK-RMSNorm, architecture dispatch for `fimbulvetr` (MLA + MoE), pure C ABI (`fimbulvetr.h`), multi-turn CLI chat, performance regression benchmark, numpy parity checks and CI |
| [`FrostModel/`](FrostModel/README.en.md) | Training pipeline (Python / PyTorch): in-house 32k BPE tokenizer, corpus download & encoding, pretraining (`--preset default|300m-deep`, the latter with QK-Norm), SFT, DPO alignment, GGUF / HF export, evaluation (ppl / gen / lmeval) |

Tech version: **FrostModel-F0.1-114M** (written to GGUF metadata key `frostmol.version`; the parameter suffix follows the preset).
Model spec: default ~114M parameters, 12 layers / d=768 / 12 heads / 4 KV heads / FFN 2560 / vocab 32000 / context 2048; a `300m-deep` preset (32 layers / FFN 3072 / QK-RMSNorm, 301.45M) is also available.

## Quick Start

### 1. Build the Inference Engine

```bash
cd Fimbulvetr
cmake -G "Visual Studio 17 2022" -A x64 -B build
cmake --build build --config Release
```

Artifacts: `build/Release/fimbulvetr.exe` (CLI) and `build/Release/fimbulvetr_core.lib` (static library).

### 2. Training & Export (requires NVIDIA GPU / CUDA)

```bash
cd FrostModel
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt

# corpus -> tokenizer -> token encoding (see FrostModel/README.en.md)
.venv\Scripts\python.exe downloadData.py
.venv\Scripts\python.exe trainTokenizer.py
.venv\Scripts\python.exe prepareData.py

# pretraining -> SFT -> DPO alignment (optional) -> GGUF export (add --preset 300m-deep for deep-slim + QK-Norm)
.venv\Scripts\python.exe train.py --targetTokens 300000000
.venv\Scripts\python.exe sft.py --ckpt checkpoints/final.pt --out checkpoints/sft.pt
.venv\Scripts\python.exe makePref.py --ckpt checkpoints/sft.pt --outDir data/pref
.venv\Scripts\python.exe dpo.py --ckpt checkpoints/sft.pt --out checkpoints/dpo.pt
.venv\Scripts\python.exe exportGguf.py --ckpt checkpoints/sft.pt --out export/frostmol-110m-sft-q8_0.gguf --quant q8_0
```

> `--noCompile`: explicitly disables `torch.compile`; when Triton is unavailable (default on Windows), train/sft/dpo fall back to eager automatically and the flag is unnecessary.

### 3. Chat

```bash
# interactive multi-turn chat (ChatML template)
Fimbulvetr\build\Release\fimbulvetr.exe -m FrostModel\export\frostmol-110m-sft-q8_0.gguf --chat

# single turn
Fimbulvetr\build\Release\fimbulvetr.exe -m FrostModel\export\frostmol-110m-sft-q8_0.gguf -p "Hello" -n 128 --temp 0.7

# kernel numerical self-test (no model required)
Fimbulvetr\build\Release\fimbulvetr.exe --selftest

# optional KV features: fp16 KV cache / sliding-window attention
set FIMBULVETR_KV_FP16=1
set FIMBULVETR_KV_WINDOW=512
```

A pure-C host gets batch prefill via `fvPrefill`, locks a reusable system prefix via `fvSetPrefix` (`fvReset` rewinds to it instead of recomputing), and reads MoE per-expert load statistics via `fvExpertLoads`; the `fimbulvetr` tiny fixture and numpy parity reference live in `Fimbulvetr/bench/parity.py`.

Weights / data / checkpoints are not stored in the repository; produce them with the pipeline above.

## CI and Performance Benchmark

- `.github/workflows/ci.yml`: on push / PR runs training-side `FrostModel/selfTest.py` (pre-tokenizer / data pipeline / model / DPO / QK-Norm preset), plus Ubuntu + Windows engine builds, `fimbulvetr --selftest` (AVX2 + forced scalar), `host_selftest` (Q8_0 / Q4_K / Fimbulvetr / fp16 KV, including prefix reuse and expert load checks), `bench/parity.py` numerical parity (QK-Norm / fimbulvetr MLA+MoE / sliding window / fp16 KV), and a tiny GGUF performance benchmark (`--min-decode-tok-s 30`, `--min-avx2-speedup 1.15`), uploading the benchmark JSON as an artifact
- Local reproduction (no real weights needed): `python FrostModel/makeTestGguf.py --out bench-fixtures/tiny-q8_0.gguf --quant q8_0`, then `python Fimbulvetr/bench/bench.py --exe Fimbulvetr/build/Release/fimbulvetr.exe --model bench-fixtures/tiny-q8_0.gguf --max-tokens 256 --threads 4 --baseline Fimbulvetr/bench/baseline.json`
- Reference baseline `Fimbulvetr/bench/baseline.json` (i7-12700KF 4-thread median): decode ≈366 tok/s, prefill ≈400 tok/s, AVX2/scalar ≈1.97×, tolerance 30%; refresh with `--save-baseline`

## Further Reading

- Engine architecture, arguments, and performance: [`Fimbulvetr/README.en.md`](Fimbulvetr/README.en.md) · [`Fimbulvetr/docs/推理架构定稿.en.md`](Fimbulvetr/docs/推理架构定稿.en.md)
- Training pipeline, VRAM, and hyperparameters: [`FrostModel/README.en.md`](FrostModel/README.en.md)

## Statement

- The model has no safety alignment, red-teaming, or content filtering; outputs must not be treated as authoritative. It is positioned as a research, teaching, and full-stack technical demonstration.
- All datasets are public resources on ModelScope, used under their respective terms; review data licenses before distributing the data or exported weights.

## License

- Code (`Fimbulvetr/`, `FrostModel/` and scripts): [Apache License 2.0](LICENSE)
- Model weights and tokenizer: [FrostMol Model License](MODEL_LICENSE.en.md) (free for research, teaching, and personal non-commercial use; commercial API and product integration require separate authorization)

Copyright 2026 Tsukikage-Studio / JingYiZhang
