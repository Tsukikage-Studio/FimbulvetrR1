# FrostModel — FrostMol-110M Minimal In-House Model Training Side

[简体中文](README.md) | English

> Tech version: **FrostModel-F0.1-114M** (F0.1 = pipeline validation release; 114M = approximate parameter scale; exported as GGUF metadata key `frostmol.version`)
> Roadmap: [docs/roadmap.html](docs/roadmap.en.html) — phased roadmap from technical proof to productivity assistant (web page)

Train a ~114M-parameter decoder-only language model from scratch (in-house 32k BPE tokenizer → pretraining → SFT → DPO alignment → GGUF export);
the output feeds directly into the in-house C++ inference engine **Fimbulvetr** (`Tools/Fimbulvetr`) for on-device execution, closing the "training + inference all in-house" loop.

## Specs (ModelConfig Defaults)

| Item | Value | Notes |
|---|---|---|
| Architecture | LLaMA-style decoder-only | RMSNorm / rotate-half RoPE / GQA / SwiGLU / tied embedding |
| Parameters | ~114M (tied embed) | 12 layers · d=768 · 12 heads · KV 4 heads · FFN 2560 · vocab 32000 |
| Context | 2048 | ropeTheta = 10000 |
| Tokenizer | In-house BPE 32k (Chinese + code + game corpus) | Pre-tokenization regex aligned branch-by-branch with Fimbulvetr C++ |
| Corpus | chinese-fineweb-edu(cci2) + game guide QA | ~88% general / 12% game domain (QA repeated 3 rounds); cleaned / quality-filtered / exact + MinHash near-deduped before encoding |
| Training budget | 2.2B tokens (Chinchilla 20×) | Single 16 GB card (RTX 5060 Ti) bf16 |
| Inference integration | Export GGUF (F16 / Q8_0) + frostmol architecture metadata | Loaded by Fimbulvetr with zero changes |

### Model Presets (`src/model.py` → `PRESETS`, selected with `train.py --preset`)

| Name | Config | Params (tied) | Notes |
|---|---|---|---|
| `default` | 12 layers · d=768 · 12 heads / 4 KV · FFN 2560 · ctx 2048 | ~114.25M | F0.1 default spec |
| `300m-deep` | 32 layers · d=768 · 12 heads / 4 KV · FFN 3072 · ctx 2048 · `qkNorm=True` | 301.45M | Deep-slim + per-head QK-RMSNorm (RMSNorm per head before RoPE, ones-initialized) |
| `114m-qknorm` | Same as `default` · `qkNorm=True` | ~114.25M | S2.1 winner (30M screen NLL -0.065, beyond the 2-sigma threshold) |

Design alignment (strictly consistent with `Tools/Fimbulvetr/src`):
- Tensor names `token_embd.weight` / `blk.N.attn_q.weight` / `ffn_gate.weight` … no QKV bias, `output.weight` not exported (tied); no QK norm by default, `qkNorm=True` additionally exports per-layer `attn_q_norm.weight` / `attn_k_norm.weight` (length head_dim) and writes `frostmol.attention.qk_norm=1`
- `exportHf.py` only supports `qkNorm=False` checkpoints (HF Llama has no per-head QK-Norm; it fails with a clear pointer to `exportGguf.py`)
- Weight dims in GGUF notation `[in, out]`, data in `[out, in]` row-major order
- Pre-tokenization rules = built-in `PRETOK_PATTERN`, aligned branch-by-branch with Fimbulvetr C++ `encodeSegment` (contractions, symbol+letter, whitespace lookback, etc.); `mirrorPieces` vs `regexPieces` compared on 3,025 samples with 0 mismatches
- ChatML template `<|im_start|>user\n…<|im_end|>\n<|im_start|>assistant\n`, consistent with `main.cpp`

## Directory

```
Tools/FrostModel/
  src/
    tok.py          pre-tokenization regex / byte mapping / BPE training / GGUF vocab metadata extraction
    model.py        model definition + ModelConfig (forward-aligned with Fimbulvetr)
    data.py         uint16 memmap dataset
    corpus.py       game CSV / parquet corpus loading
    quality.py      document cleaning + rule-based quality gate + document digest (dedup / val split hash)
    dedup.py        exact dedup (blake2b-128) + MinHash-LSH near dedup
    ggufWriter.py   GGUF v3 writer (F32 / F16 / Q8_0 / Q4_0 / Q4_K)
  downloadData.py   download corpus -> data/raw/
  trainTokenizer.py train BPE 32k in-house -> data/tokenizer/tokenizer.json
  prepareData.py    data pipeline (clean / quality filter / dedup / doc boundaries) + encoding -> data/tokens/train.bin + val.bin + meta.json
  train.py          pretraining loop (resume / validation / best)
  runExp.py         experiment runner: isolated experiments/<id>/ + exp.json + train.log + metrics.jsonl
  sft.py            ChatML SFT (alpaca Chinese + game QA)
  makePref.py       build DPO preference pairs (SFT reference answer = chosen, SFT sample = rejected)
  dpo.py            DPO alignment training (frozen reference model, policy-only optimization)
  makeTestGguf.py   deterministic tiny GGUF fixture generator (CI / benchmark / parity); supports --arch frostmol|fimbulvetr and --qkNorm
  exportGguf.py     export GGUF loadable by Fimbulvetr
  exportHf.py       export HF Llama format (safetensors, directly usable with transformers/lm-eval, with numerical cross-check against the in-house forward)
  evalModel.py      three-in-one evaluation: full val.bin perplexity / fixed-prompt greedy generation smoke / lm-eval benchmark wrapper
  evalExp.py        frozen two-suite val runner (new 2.0M val + 1.63M frozen anchor) -> eval.json + eval_log.jsonl
  selfTest.py       lightweight self-test (pre-tokenization regex + data pipeline + model forward + DPO loss + QK-Norm/300m-deep preset)
  scripts/setupEnv.ps1  create project-local .venv and install PyTorch cu128
  scripts/setupEnv.bat  same for cmd.exe (pure ASCII + CRLF)
  scripts/runResumable.ps1  disconnect supervisor: auto-restarts long runs with --autoResume
```

## Execution Order (manually triggered)

```powershell
# 0) Environment: project-local .venv (auto-detects py -3.9 / Python 3.9+; Blackwell sm_120 requires cu128)
#    PowerShell:
powershell -ExecutionPolicy Bypass -File scripts\setupEnv.ps1
#    cmd.exe (no Python in PATH on this machine; bare `python` hits the WindowsApps stub; use py -3.9 or this bat):
scripts\setupEnv.bat

# All subsequent commands use the venv python (cmd: .venv\Scripts\python.exe, or run .venv\Scripts\activate.bat first)
$py = ".venv\Scripts\python.exe"

# 1) Download corpus (~2.9GB: 3 cci2 parquet shards + game guides + alpaca SFT)
& $py downloadData.py

# 2) Train tokenizer (sample 400M chars, a few minutes)
& $py trainTokenizer.py

# 3) Self-test (optional; confirm regex/model are fine)
& $py selfTest.py

# 4) Data pipeline (clean / quality filter / exact + MinHash near dedup / doc boundaries) + encode into token bins (~10-30 min)
& $py prepareData.py

# 5) Pretraining (10-24 hours expected, depending on real GPU throughput; Ctrl+C to stop and resume)
& $py train.py --targetTokens 2200000000

# 6) SFT (~30 min)
& $py sft.py --ckpt checkpoints/final.pt --out checkpoints/sft.pt

# 6.5) DPO alignment (optional: rejections sampled from the SFT model, reference answers as chosen)
& $py makePref.py --ckpt checkpoints/sft.pt --outDir data/pref
& $py dpo.py --ckpt checkpoints/sft.pt --out checkpoints/dpo.pt

# 7) Export GGUF and hand over to Fimbulvetr (switch --ckpt to checkpoints/dpo.pt after DPO)
& $py exportGguf.py --ckpt checkpoints/sft.pt --out export/frostmol-110m-sft-q8_0.gguf --quant q8_0
Tools\Fimbulvetr\build\Release\fimbulvetr.exe -m Tools\FrostModel\export\frostmol-110m-sft-q8_0.gguf -p "Hello, introduce yourself" -n 64

# 8) Export HF Llama format (directly loadable by transformers / vLLM / lm-eval; includes per-point numerical check against the in-house forward)
& $py exportHf.py --ckpt checkpoints/sft.pt --out export/hf-sft

# 9) Evaluation (see evalModel.py, three-in-one)
& $py evalModel.py --ckpt checkpoints/final.pt --mode ppl                  # full val.bin perplexity (canonical)
& $py evalModel.py --ckpt checkpoints/final.pt --mode ppl --maxWindows 64  # fast sampling (for monitoring during training)
& $py evalModel.py --ckpt checkpoints/sft.pt --mode gen                    # fixed-prompt greedy generation smoke
& $py evalModel.py --ckpt export/hf-sft --mode lmeval --tasks ceval-valid_computer_network  # public benchmark (needs pip install lm-eval)
```

## Key Parameters Cheat Sheet

- `prepareData.py --targetTokens 2200000000 --valTokens 2000000 --valPermille 2 --gameRepeat 3`
- Data pipeline (all ON by default; `meta.json` `pipeline` section records per-document filter/dedup/truncation stats):
  - Cleaning: normalize newlines, strip control / zero-width / `\ufffd` chars; quality rules: `--minChars 50` (too short), `--maxBadRatio 0.02` (bad chars), `--minCjkRatio 0.02` (non-Chinese), `--maxJunkRatio 0.4` (invalid chars), `--minUniqueLineRatio 0.5` (repeated lines), `--minUniqueNgramRatio 0.3` (repetitive n-grams)
  - Dedup: exact (blake2b-128 digest set) + MinHash-LSH (5-byte shingles, 32-dim signatures, 8 bands × 4 rows, `--nearThreshold 0.8`)
  - Document boundaries: each document is encoded independently (no cross-document BPE merges), truncated at `--maxDocTokens 4096`, with `<|endoftext|>` appended
  - Val split: deterministic by document-digest hash (`--valPermille` per-mille), disjoint from train at the document level (fixes the old leakage where val docs also appeared in train)
  - A/B switches: `--noClean` / `--noQuality` / `--noDedup` / `--noNearDedup`; `--maxDocs N` scans only the first N general documents for quick smoke runs
- `train.py --seqLen 1024 --microBatch 4 --gradAccum 8` (32768 tokens per step; if VRAM is tight, drop microBatch to 2 and raise gradAccum to 16 — total tokens unchanged)
- `train.py --preset default|300m-deep` (300m-deep = 32 layers / FFN 3072 / QK-RMSNorm; resume validates the checkpoint config against the preset)
- `train.py --resume checkpoints/latest.pt` resume training; `--autoResume` automatically picks the highest-step `latest.pt`/`best.pt`/`final.pt` in `outDir` (model + optimizer + RNG state are saved, so sample order continues exactly; already-completed runs exit without restarting)
- `scripts/runResumable.ps1 -ExpId <id> -TrainArgs "--preset 114m-s2 ..."` supervisor for long runs: on abnormal child exit it relaunches from the newest `--saveEvery` checkpoint and logs events to `supervisor.log`; create `experiments/<id>/STOP` to stop gracefully before the next relaunch
- `train.py --override key=value` (repeatable; model keys = `ModelConfig` fields like `nLayer`/`qkNorm`/`ropeTheta`, train keys = `lr`/`seqLen`/`betas`, ...; `--configJson path.json` accepts flat or `{model,train,overrides}`) — run shape/hyperparameter experiments without code edits
- `train.py --evalWindows 32` (default: fixed first 32 val windows for deterministic in-loop validation; `0` falls back to legacy random `--evalIters`); `--expId <id>` appends `metrics.jsonl`; `--benchSteps N` runs N steps only and writes throughput/peak-VRAM `bench.json`
- `runExp.py --id <id> --note "..." -- --preset default --override lr=8e-4 ...` writes to `experiments/<id>/` (`exp.json` / `train.log` / `metrics.jsonl` / checkpoints) and never overwrites `checkpoints/`
- `exportGguf.py --quant f16|q8_0|q4_0|q4_k|f32` (Q8_0 weights ~115MB, Q4_0 / Q4_K ~63MB, F16 ~220MB; Q4_K is the ggml 256-value/144-byte super-block, file_type 14 = Q4_K_S; `qkNorm=True` checkpoints also write `attn_q_norm` / `attn_k_norm` and `frostmol.attention.qk_norm=1`, and `frostmol.version` derives its suffix from the real parameter count, e.g. `FrostModel-F0.1-301M`)
- `makePref.py --ckpt checkpoints/sft.pt --numPairs 1000 --maxNew 80 --temp 0.9 --valCount 100` (writes `data/pref/{train,val}.jsonl` + `meta.json`)
- `dpo.py --ckpt checkpoints/sft.pt --beta 0.1 --lr 5e-7 --epochs 1 --microBatch 2 --gradAccum 4` (`--refCkpt` for a separate reference model; `--maxSteps` for smoke runs)
- `exportHf.py --dtype float32|bfloat16` (default f32 preserves evaluation bit precision; cross-check threshold 1e-3, non-zero exit code if exceeded)
- `evalModel.py --mode ppl` (canonical) vs `--maxWindows N` (sampled, log marks SAMPLED); `--mode lmeval` uses the HF directory
- `evalExp.py --ckpt checkpoints/final.pt [--gen]`: runs both suites in one pass — new val `data/tokens/val.bin` (2.0M, main metric) + cross-corpus anchor `experiments/frozen_val_912m.bin` (1.63M); `checkpoints/*` writes `experiments/baseline/eval_<stem>.json`, `experiments/<id>/*` writes that dir's `eval.json`, and each run appends to `experiments/eval_log.jsonl`

## Data Pipeline Measurements

S1 expanded corpus (8 × cci2 shards = 2,400,000 docs, 300,000 docs per shard at ~900MB, ≈7.48GB total + 49,428 game QA rows); `prepareData.py --targetTokens 2200000000 --valTokens 2000000 --valPermille 2 --gameRepeat 3` took **1199.7 s**:

- General corpus scanned 2,217,300 docs (stops once the 2.2B train target is reached): quality gate rejected 522 (`repeated_lines` 440 / `bad_chars` 114 / `junk_heavy` 23 / `low_cjk` 26 / `too_short` 2 / `repetitive` 1), MinHash near-duplicates 903 (0 exact duplicates — cci2 is already deduplicated), truncated at 4096 tokens 29,863 (1.3%), accepted 2,213,504 (trainDocs 2,211,347 / valDocs 2,157)
- The `--valTokens 2000000` cap is hit first: `valOverflow=2286` docs are dropped by design (never routed back to train, keeping document-level disjointness)
- Game QA 49,428 rows: 10,103 exact duplicates (20.4%) + 429 near-duplicates + 96 filtered (`too_short` 85 / `junk_heavy` 11) → 38,800 accepted and replayed 3 rounds (48.9M tokens vs 68.4M under the old no-dedup pipeline)
- Output: train **2,200,105,339** tokens (4.40GB uint16 bin; general 2,151,225,760 + game 48,879,579) + val **2,000,613** tokens (4.00MB bin, 2,157 docs; the first 1,628,056 tokens of the new val equal the old 912M-corpus val exactly, followed by 361 new docs)
- Historical reference (F0.1 first 3-shard 912M corpus): took 474.8 s, train **912.0M** tokens (general 863.1M + game 48.9M) + val **1.63M** tokens (1,796 docs; frozen as `experiments/frozen_val_912m.bin`)
- All thresholds and switches are recorded in `meta.json` `pipeline`; `--noClean/--noQuality/--noDedup/--noNearDedup` allow A/B (20k-doc smoke: pipeline ON 67.9M tokens / 31.3 s vs OFF 87.0M tokens / 17.7 s; the gap is mostly game duplicate removal)

## DPO Alignment Round

- Data: `makePref.py` reuses the SFT alpaca + game QA prompts; chosen = reference answer, rejected = temperature sample from the SFT checkpoint (on-policy; default `--maxNew 80 --temp 0.9 --topK 40 --topP 0.9`), splits out a validation set via `--valCount`, and writes `data/pref/meta.json`
- Training: `dpo.py` implements the standard DPO loss `-log sigmoid(β·[(logπw−logπl)−(logπref_w−logπref_l)])`; log-probs accumulate completion tokens only (prompt positions masked); the reference model is a frozen copy of the initial SFT weights (`--refCkpt` can point elsewhere); validation logs loss / preference accuracy / margin
- Checkpoint fields stay compatible with `sft.py` (`model` / `config` / `step`, plus `dpo=true`, `dpoBeta`) and export directly to GGUF or feed `evalModel.py`
- Smoke: on RTX 5060 Ti, generating 20 preference pairs takes ~21s and 3 DPO steps ~10s; `selfTest.py` checks the analytic formula and loss decrease on a tiny model

## Notes

- `val loss` in training logs: for a small model in the 0.5B class after 2.2B tokens, loss lands roughly at 2.6-3.2 (32k Chinese vocab); generations form sentences but are not guaranteed factually correct — the expected level for a "pure technical proof demo".
- Model weights, token bins, and data/raw live under this directory (`data/`, `checkpoints/`, `export/`), excluded from P4, local/demo use only.
- No changes needed on the inference side: Fimbulvetr reads the `general.architecture=frostmol` GGUF metadata set; this exporter aligns field-by-field with `gguf.cpp` / `model.cpp` / `tokenizer.cpp`.

## License

- Training code: [Apache License 2.0](../LICENSE)
- Model weights and tokenizer: [FrostMol Model License](../MODEL_LICENSE.en.md)

Copyright 2026 Tsukikage-Studio / JingYiZhang
