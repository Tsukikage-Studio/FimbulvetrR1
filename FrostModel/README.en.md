# FrostModel — FrostMol-110M Minimal In-House Model Training Side

[简体中文](README.md) | English

> Tech version: **FrostModel-F0.1-114M** (F0.1 = pipeline validation release; 114M = approximate parameter scale; exported as GGUF metadata key `frostmol.version`)
> Roadmap: [docs/roadmap.html](docs/roadmap.en.html) — phased roadmap from technical proof to productivity assistant (web page)

Train a ~114M-parameter decoder-only language model from scratch (in-house 32k BPE tokenizer → pretraining → SFT → GGUF export);
the output feeds directly into the in-house C++ inference engine **Fimbulvetr** (`Tools/Fimbulvetr`) for on-device execution, closing the "training + inference all in-house" loop.

## Specs (ModelConfig Defaults)

| Item | Value | Notes |
|---|---|---|
| Architecture | LLaMA-style decoder-only | RMSNorm / rotate-half RoPE / GQA / SwiGLU / tied embedding |
| Parameters | ~114M (tied embed) | 12 layers · d=768 · 12 heads · KV 4 heads · FFN 2560 · vocab 32000 |
| Context | 2048 | ropeTheta = 10000 |
| Tokenizer | In-house BPE 32k (Chinese + code + game corpus) | Pre-tokenization regex aligned branch-by-branch with Fimbulvetr C++ |
| Corpus | chinese-fineweb-edu(cci2) + game guide QA | ~88% general / 12% game domain (QA repeated 3 rounds) |
| Training budget | 2.2B tokens (Chinchilla 20×) | Single 16 GB card (RTX 5060 Ti) bf16 |
| Inference integration | Export GGUF (F16 / Q8_0) + frostmol architecture metadata | Loaded by Fimbulvetr with zero changes |

Design alignment (strictly consistent with `Tools/Fimbulvetr/src`):
- Tensor names `token_embd.weight` / `blk.N.attn_q.weight` / `ffn_gate.weight` … no QKV bias, no QK norm, `output.weight` not exported (tied)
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
    ggufWriter.py   GGUF v3 writer (F32 / F16 / Q8_0)
  downloadData.py   download corpus -> data/raw/
  trainTokenizer.py train BPE 32k in-house -> data/tokenizer/tokenizer.json
  prepareData.py    encode corpus -> data/tokens/train.bin + val.bin + meta.json
  train.py          pretraining loop (resume / validation / best)
  sft.py            ChatML SFT (alpaca Chinese + game QA)
  exportGguf.py     export GGUF loadable by Fimbulvetr
  exportHf.py       export HF Llama format (safetensors, directly usable with transformers/lm-eval, with numerical cross-check against the in-house forward)
  evalModel.py      three-in-one evaluation: full val.bin perplexity / fixed-prompt greedy generation smoke / lm-eval benchmark wrapper
  selfTest.py       lightweight self-test (pre-tokenization regex + model forward)
  scripts/setupEnv.ps1  create project-local .venv and install PyTorch cu128
  scripts/setupEnv.bat  same for cmd.exe (pure ASCII + CRLF)
```

## Execution Order (manually triggered by Baiye)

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

# 4) Encode corpus into token bins (2.2B train + 2M val, ~10-30 min)
& $py prepareData.py

# 5) Pretraining (10-24 hours expected, depending on real GPU throughput; Ctrl+C to stop and resume)
& $py train.py --targetTokens 2200000000

# 6) SFT (~30 min)
& $py sft.py --ckpt checkpoints/final.pt --out checkpoints/sft.pt

# 7) Export GGUF and hand over to Fimbulvetr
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

- `prepareData.py --targetTokens 2200000000 --valTokens 2000000 --gameRepeat 3`
- `train.py --seqLen 1024 --microBatch 4 --gradAccum 8` (32768 tokens per step; if VRAM is tight, drop microBatch to 2 and raise gradAccum to 16 — total tokens unchanged)
- `train.py --resume checkpoints/latest.pt` resume training
- `exportGguf.py --quant f16|q8_0|f32` (Q8_0 weights ~115MB, F16 ~220MB)
- `exportHf.py --dtype float32|bfloat16` (default f32 preserves evaluation bit precision; cross-check threshold 1e-3, non-zero exit code if exceeded)
- `evalModel.py --mode ppl` (canonical) vs `--maxWindows N` (sampled, log marks SAMPLED); `--mode lmeval` uses the HF directory

## Notes

- `val loss` in training logs: for a small model in the 0.5B class after 2.2B tokens, loss lands roughly at 2.6-3.2 (32k Chinese vocab); generations form sentences but are not guaranteed factually correct — the expected level for a "pure technical proof demo".
- Model weights, token bins, and data/raw live under this directory (`data/`, `checkpoints/`, `export/`), excluded from P4, local/demo use only.
- No changes needed on the inference side: Fimbulvetr reads the `general.architecture=frostmol` GGUF metadata set; this exporter aligns field-by-field with `gguf.cpp` / `model.cpp` / `tokenizer.cpp`.

## License

- Training code: [Apache License 2.0](../LICENSE)
- Model weights and tokenizer: [FrostMol Model License](../MODEL_LICENSE.en.md)

Copyright 2026 Tsukikage-Studio / Baiye (frost-zjy)
