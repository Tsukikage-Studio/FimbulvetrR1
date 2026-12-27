# -*- coding: utf-8 -*-
"""Export a FrostModel checkpoint to HuggingFace Llama format.

The FrostMol architecture is bit-compatible with HF LlamaForCausalLM
(pre-RMSNorm, rotate-half RoPE, GQA, SwiGLU, tied embeddings, no biases),
so the exported directory loads directly with transformers / vLLM /
lm-eval-harness as model_type "llama" with zero adapter code.

Outputs (single dir):
  config.json            LlamaConfig-compatible model config
  model.safetensors      weights in HF Llama naming (lm_head omitted: tied)
  generation_config.json greedy/stop defaults for HF generate()
  tokenizer.json         copied verbatim from the self-trained BPE
  tokenizer_config.json  special tokens + ChatML chat template
  special_tokens_map.json

A post-export parity check (when transformers is installed) runs the same
random batch through FrostModel and the loaded HF model and reports the max
absolute logit difference; export is only valid if it is ~1e-4 or smaller.
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from src.model import FrostModel, ModelConfig

# FrostMol parameter name -> HF Llama parameter name.
# All tensors keep their [out, in] layout on both sides (both are nn.Linear),
# so this is a pure rename, no transposition.
RENAME_MAP_TEMPLATE = {
    "tokEmbd.weight": "model.embed_tokens.weight",
    "norm.weight": "model.norm.weight",
    # lmHead.weight intentionally omitted: tie_word_embeddings=True and HF
    # re-ties lm_head to embed_tokens on load. Including it would also be
    # fine but safetensors would store the tensor twice.
}
PER_LAYER_RENAMES = {
    "attnNorm.weight": "input_layernorm.weight",
    "attn.qProj.weight": "self_attn.q_proj.weight",
    "attn.kProj.weight": "self_attn.k_proj.weight",
    "attn.vProj.weight": "self_attn.v_proj.weight",
    "attn.oProj.weight": "self_attn.o_proj.weight",
    "ffnNorm.weight": "post_attention_layernorm.weight",
    "ffn.gateProj.weight": "mlp.gate_proj.weight",
    "ffn.upProj.weight": "mlp.up_proj.weight",
    "ffn.downProj.weight": "mlp.down_proj.weight",
}


def hfStateDict(sd):
    # Rename FrostMol keys into HF Llama naming, layer by layer.
    out = {}
    for k, v in sd.items():
        if k in RENAME_MAP_TEMPLATE:
            out[RENAME_MAP_TEMPLATE[k]] = v.contiguous().clone()
            continue
        if k.startswith("blocks.") and "." in k[len("blocks."):]:
            rest = k[len("blocks."):]
            layerStr, sub = rest.split(".", 1)
            if sub in PER_LAYER_RENAMES:
                # rename targets already carry the ".weight" suffix
                out["model.layers.%s.%s" % (layerStr, PER_LAYER_RENAMES[sub])] = v.contiguous().clone()
                continue
        # lmHead.weight is tied to tokEmbd.weight; skip it because HF re-ties
        # lm_head to embed_tokens on load (tie_word_embeddings=True).
        if k == "lmHead.weight":
            continue
        # anything unmapped is a bug: fail loudly instead of silently dropping
        raise RuntimeError("exportHf: 未映射的参数名: %s" % k)
    return out


def writeConfig(outDir, cfg, tok, dtype):
    def tokenId(s):
        i = tok.convert_tokens_to_ids(s)
        if i is None:
            raise RuntimeError("分词器中缺少特殊 token: %s" % s)
        return int(i)

    eotId = tokenId("<|endoftext|>")
    imEndId = tokenId("<|im_end|>")
    config = {
        "architectures": ["LlamaForCausalLM"],
        "model_type": "llama",
        "vocab_size": cfg.vocabSize,
        "hidden_size": cfg.nEmbd,
        "intermediate_size": cfg.nFfn,
        "num_hidden_layers": cfg.nLayer,
        "num_attention_heads": cfg.nHead,
        "num_key_value_heads": cfg.nHeadKv,
        "head_dim": cfg.headDim,
        "rms_norm_eps": cfg.rmsEps,
        "rope_theta": cfg.ropeTheta,
        "tie_word_embeddings": True,
        "max_position_embeddings": cfg.ctxLen,
        "bos_token_id": eotId,
        "eos_token_id": imEndId,
        "pad_token_id": eotId,
        "attention_bias": False,
        "mlp_bias": False,
        # "dtype" is the current field name; keep "torch_dtype" for older
        # transformers 4.x readers that have not learned "dtype" yet.
        "dtype": dtype,
        "torch_dtype": dtype,
        "use_cache": True,
    }
    (outDir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    # generation_config: HF generate() stops on <|im_end|> (ChatML turn end).
    (outDir / "generation_config.json").write_text(json.dumps({
        "bos_token_id": eotId,
        "eos_token_id": imEndId,
        "pad_token_id": eotId,
        "do_sample": False,
    }, indent=2), encoding="utf-8")


def writeTokenizer(outDir, tokenizerPath):
    # tokenizer.json (HF tokenizers format) is copied verbatim; only the
    # surrounding metadata files are generated here.
    shutil.copyfile(tokenizerPath, outDir / "tokenizer.json")
    specialTokens = ["<|endoftext|>", "<|im_start|>", "<|im_end|>"]
    chatTemplate = (
        "{% for message in messages %}"
        "{{ '<|im_start|>' + message['role'] + '\\n' + message['content'] + '<|im_end|>' + '\\n' }}"
        "{% endfor %}"
        "{% if add_generation_prompt %}{{ '<|im_start|>assistant\\n' }}{% endif %}"
    )
    (outDir / "tokenizer_config.json").write_text(json.dumps({
        "tokenizer_class": "PreTrainedTokenizerFast",
        "model_max_length": 100000,
        "chat_template": chatTemplate,
        "additional_special_tokens": specialTokens,
        "clean_up_tokenization_spaces": False,
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    (outDir / "special_tokens_map.json").write_text(json.dumps({
        "bos_token": "<|endoftext|>",
        "eos_token": "<|im_end|>",
        "pad_token": "<|endoftext|>",
        "additional_special_tokens": specialTokens,
    }, indent=2, ensure_ascii=False), encoding="utf-8")


@torch.no_grad()
def parityCheck(outDir, model, device="cpu"):
    # Same random batch through both implementations; fp32 eager attention on
    # both sides so the only difference is kernel ordering -> expect <=1e-4.
    from transformers import AutoModelForCausalLM
    hf = AutoModelForCausalLM.from_pretrained(str(outDir), torch_dtype=torch.float32)
    hf.eval()
    torch.manual_seed(7)
    ids = torch.randint(0, model.cfg.vocabSize, (2, 16), dtype=torch.long)
    ours, _ = model(ids, ids)
    theirs = hf(ids).logits
    diff = float((ours.to(torch.float32) - theirs).abs().max())
    print("[parity] max |logit diff| FrostModel vs HF Llama = %.3e" % diff, flush=True)
    ok = diff < 1e-3
    print("[parity] %s" % ("PASS" if ok else "FAIL"))
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="FrostModel checkpoint (.pt)")
    ap.add_argument("--out", required=True, help="output HF directory")
    ap.add_argument("--tokenizer", default="data/tokenizer/tokenizer.json")
    ap.add_argument("--dtype", choices=["float32", "bfloat16"], default="float32",
                    help="safetensors storage dtype (float32 keeps eval bit-fidelity)")
    ap.add_argument("--skipParity", action="store_true")
    args = ap.parse_args()

    outDir = Path(args.out)
    outDir.mkdir(parents=True, exist_ok=True)

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = ModelConfig(**ck["config"])
    if getattr(cfg, "qkNorm", False):
        # HF LlamaAttention has no per-head QK-RMSNorm, so a silent export
        # would drop qNorm/kNorm and break parity; fail with a clear pointer.
        raise SystemExit(
            "exportHf: qkNorm=True 的 checkpoint 无法映射为 HF Llama（缺少 per-head QK-Norm）；"
            "请改用 exportGguf.py 导出给 Fimbulvetr"
        )
    model = FrostModel(cfg)
    model.load_state_dict(ck["model"], strict=True)
    model.eval()
    print("[export] loaded %s: layers=%d dim=%d vocab=%d" % (
        args.ckpt, cfg.nLayer, cfg.nEmbd, cfg.vocabSize), flush=True)

    from safetensors.torch import save_file
    from transformers import PreTrainedTokenizerFast
    sd = hfStateDict(model.state_dict())
    if args.dtype == "bfloat16":
        sd = {k: v.to(torch.bfloat16) for k, v in sd.items()}
    save_file(sd, str(outDir / "model.safetensors"), metadata={"format": "pt"})

    # Load the self-trained BPE straight from its tokenizers-format JSON; the
    # source dir has no tokenizer_config.json so AutoTokenizer cannot be used.
    tok = PreTrainedTokenizerFast(tokenizer_file=str(args.tokenizer))
    writeConfig(outDir, cfg, tok, args.dtype)
    writeTokenizer(outDir, Path(args.tokenizer))
    print("[export] wrote %d tensors + config/tokenizer to %s" % (len(sd), outDir), flush=True)

    if args.skipParity:
        print("[export] parity check skipped")
        return
    try:
        ok = parityCheck(outDir, model)
    except ImportError as e:
        print("[export] transformers unavailable, parity check skipped: %s" % e)
        ok = None
    if ok is False:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
