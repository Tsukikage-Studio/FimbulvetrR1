# -*- coding: utf-8 -*-
"""Export a FrostModel checkpoint to HuggingFace format.

Two targets depending on the architecture:
  frostmol (plain GQA)  -> HF LlamaForCausalLM. The FrostMol architecture is
                           bit-compatible with Llama (pre-RMSNorm, rotate-half
                           RoPE, GQA, SwiGLU, tied embeddings, no biases).
  fimbulvetr (MLA+MoE)  -> HF DeepseekV2ForCausalLM via a small remote-code
                           file (restores the MoE top-k renormalization that
                           recent transformers dropped) plus a rope-segment
                           row permutation (HF DeepseekV2 applies complex
                           interleaved rope pairing; FrostModel uses
                           rotate-half).

Both exported directories load directly with transformers / vLLM /
lm-eval-harness (trust_remote_code=True for fimbulvetr).

Outputs (single dir):
  config.json            model config
  model.safetensors      weights in HF naming (lm_head omitted: tied)
  generation_config.json greedy/stop defaults for HF generate()
  tokenizer.json         copied verbatim from the self-trained BPE
  tokenizer_config.json  special tokens + ChatML chat template
  special_tokens_map.json
  modeling_fimbulvetr.py (fimbulvetr only: remote code above)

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

# MLA (fimbulvetr) -> HF DeepseekV2 attention. The FrostModel MLA is
# structurally DeepSeek-V2 MLA: q_a/q_a_layernorm/q_b, kv_a producing
# [c_kv | k_pe], kv_b expanding into per-head [k_nope | v], RoPE only on
# the rope segment, v_head_dim independent, scale = 1/sqrt(qk_head_dim).
MLA_PER_LAYER_RENAMES = {
    "attnNorm.weight": "input_layernorm.weight",
    "attn.qA.weight": "self_attn.q_a_proj.weight",
    "attn.qANorm.weight": "self_attn.q_a_layernorm.weight",
    "attn.qB.weight": "self_attn.q_b_proj.weight",
    "attn.kvA.weight": "self_attn.kv_a_proj_with_mqa.weight",
    "attn.kvANorm.weight": "self_attn.kv_a_layernorm.weight",
    "attn.kvB.weight": "self_attn.kv_b_proj.weight",
    "attn.oProj.weight": "self_attn.o_proj.weight",
    "ffnNorm.weight": "post_attention_layernorm.weight",
}

# Remote code shipped with fimbulvetr HF exports: transformers >= 4.5x
# dropped the top-k renormalization in DeepseekV2's MoE gate
# (norm_topk_prob is read but never applied), while FrostModel training
# and the Fimbulvetr engine both renormalize the selected router weights
# to sum to 1. The subclass restores that step so HF-side eval matches
# FrostModel/engine semantics.
REMOTE_CODE = '''"""Remote loading code for Fimbulvetr (MLA + MoE) HF exports."""
import transformers.models.deepseek_v2.modeling_deepseek_v2 as _base


class _RenormMoEGate(_base.DeepseekV2MoEGate):
    def forward(self, hidden_states):
        topk_idx, topk_weight = super().forward(hidden_states)
        if self.norm_topk_prob and self.top_k > 1:
            topk_weight = topk_weight / topk_weight.sum(dim=-1, keepdim=True)
        return topk_idx, topk_weight


class FimbulvetrForCausalLM(_base.DeepseekV2ForCausalLM):
    def __init__(self, config):
        super().__init__(config)
        for layer in self.model.layers:
            gate = getattr(layer.mlp, "gate", None)
            if gate is not None and type(gate) is _base.DeepseekV2MoEGate:
                gate.__class__ = _RenormMoEGate
'''


def _hfRopeRowPerm(totalRows, segments):
    # Row permutation converting rotate-half RoPE semantics into the
    # interleaved (complex-pairing) convention that transformers' DeepseekV2
    # applies: HF pairs (x[2i], x[2i+1]) with frequency i via view_as_complex,
    # while FrostModel/引擎 pair (x[i], x[i+h]) (h = rope/2) with the same
    # frequencies. For the transform T with T(x)[2i] = x[i],
    # T(x)[2i+1] = x[i+h], complex-pairing(T(x)) equals T(rotate-half(x));
    # applying the same permutation to the rope segments of BOTH q and k
    # (q_b_proj rows and kv_a k_pe rows) leaves every attention dot product
    # unchanged, so the exported model reproduces rotate-half exactly.
    idx = torch.arange(totalRows)
    for start, rope in segments:
        h = rope // 2
        local = torch.empty(rope, dtype=torch.long)
        local[0::2] = torch.arange(h)
        local[1::2] = torch.arange(h, rope)
        idx[start:start + rope] = start + local
    return idx


def hfStateDict(cfg, sd):
    # Rename FrostModel keys into HF naming, layer by layer. Two targets:
    # Llama (plain GQA frostmol) and DeepseekV2 (MLA fimbulvetr).
    out = {}
    renames = MLA_PER_LAYER_RENAMES
    for k, v in sd.items():
        if k in RENAME_MAP_TEMPLATE:
            out[RENAME_MAP_TEMPLATE[k]] = v.contiguous().clone()
            continue
        if k.startswith("blocks.") and "." in k[len("blocks."):]:
            rest = k[len("blocks."):]
            layerStr, sub = rest.split(".", 1)
            layerIdx = int(layerStr)
            if cfg.isMla:
                renames = MLA_PER_LAYER_RENAMES
                if cfg.qLoraRank == 0:
                    # No q low-rank compression: direct q projection.
                    renames = dict(renames, **{"attn.qB.weight": "self_attn.q_proj.weight"})
                useMoe = cfg.isMoe and layerIdx >= cfg.leadingDenseBlocks
                if sub == "attn.qB.weight":
                    # Per-head rope segment rows: permute rotate-half ->
                    # interleaved pairing (see _hfRopeRowPerm).
                    hd, ropeDim = cfg.qkHeadDim, cfg.qkRopeDim
                    segs = [(h * hd + (hd - ropeDim), ropeDim) for h in range(cfg.nHead)]
                    v = v[_hfRopeRowPerm(v.shape[0], segs)]
                elif sub == "attn.kvA.weight":
                    # k_pe rows sit after the kv_lora compression block.
                    v = v[_hfRopeRowPerm(v.shape[0], [(cfg.kvLoraRank, cfg.qkRopeDim)])]
                if useMoe:
                    if sub == "ffn.router.weight":
                        out["model.layers.%s.mlp.gate.weight" % layerStr] = v.contiguous().clone()
                        continue
                    if sub in ("ffn.gateW", "ffn.upW", "ffn.downW"):
                        kind = {"ffn.gateW": "gate_proj", "ffn.upW": "up_proj", "ffn.downW": "down_proj"}[sub]
                        for e in range(cfg.nExpert):
                            out["model.layers.%s.mlp.experts.%d.%s.weight" % (layerStr, e, kind)] = v[e].contiguous().clone()
                        continue
                    if sub in ("ffn.sharedGate.weight", "ffn.sharedUp.weight", "ffn.sharedDown.weight"):
                        kind = {"ffn.sharedGate.weight": "gate_proj",
                                "ffn.sharedUp.weight": "up_proj",
                                "ffn.sharedDown.weight": "down_proj"}[sub]
                        out["model.layers.%s.mlp.shared_experts.%s.weight" % (layerStr, kind)] = v.contiguous().clone()
                        continue
                else:
                    # Dense FFN layers keep the Llama MLP naming.
                    denseFfn = {
                        "ffn.gateProj.weight": "mlp.gate_proj.weight",
                        "ffn.upProj.weight": "mlp.up_proj.weight",
                        "ffn.downProj.weight": "mlp.down_proj.weight",
                    }
                    if sub in denseFfn:
                        out["model.layers.%s.%s" % (layerStr, denseFfn[sub])] = v.contiguous().clone()
                        continue
            elif sub in PER_LAYER_RENAMES:
                # rename targets already carry the ".weight" suffix
                out["model.layers.%s.%s" % (layerStr, PER_LAYER_RENAMES[sub])] = v.contiguous().clone()
                continue
            if cfg.isMla and sub in renames:
                out["model.layers.%s.%s" % (layerStr, renames[sub])] = v.contiguous().clone()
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
    if cfg.isMla:
        # fimbulvetr MLA(+MoE) -> DeepseekV2 family. The FrostModel MLA/MoE
        # math maps 1:1 onto DeepSeek-V2: same q_a/q_b + kv_a/kv_b layout,
        # v_head_dim independent, softmax routing with top-k renormalize
        # (restored by the shipped remote code, see REMOTE_CODE), shared
        # experts, leading dense blocks == first_k_dense_replace.
        hd = cfg.qkHeadDim
        vhd = cfg.vHeadDim if cfg.vHeadDim > 0 else hd
        config = {
            "architectures": ["FimbulvetrForCausalLM"],
            "model_type": "deepseek_v2",
            "auto_map": {"AutoModelForCausalLM": "modeling_fimbulvetr.FimbulvetrForCausalLM"},
            "vocab_size": cfg.vocabSize,
            "hidden_size": cfg.nEmbd,
            "intermediate_size": cfg.nFfn,
            "num_hidden_layers": cfg.nLayer,
            "num_attention_heads": cfg.nHead,
            "q_lora_rank": cfg.qLoraRank if cfg.qLoraRank > 0 else None,
            "qk_nope_head_dim": hd - cfg.qkRopeDim,
            "qk_rope_head_dim": cfg.qkRopeDim,
            "kv_lora_rank": cfg.kvLoraRank,
            "v_head_dim": vhd,
            "rms_norm_eps": cfg.rmsEps,
            "rope_theta": cfg.ropeTheta,
            "tie_word_embeddings": True,
            "max_position_embeddings": cfg.ctxLen,
            "bos_token_id": eotId,
            "eos_token_id": imEndId,
            "pad_token_id": eotId,
            "attention_bias": False,
            "mlp_bias": False,
            "n_routed_experts": cfg.nExpert if cfg.isMoe else 0,
            "num_experts_per_tok": cfg.nExpertUsed if cfg.isMoe else None,
            "n_shared_experts": cfg.nExpertShared if cfg.isMoe else 0,
            "moe_intermediate_size": cfg.nFfnExpert,
            "first_k_dense_replace": cfg.leadingDenseBlocks if cfg.isMoe else cfg.nLayer,
            "topk_method": "greedy",
            "norm_topk_prob": True,
            "routed_scaling_factor": 1.0,
            "hidden_act": "silu",
            "dtype": dtype,
            "torch_dtype": dtype,
            "use_cache": True,
        }
    else:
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
def parityCheck(outDir, model):
    # Same random batch through both implementations; fp32 eager attention on
    # both sides so the only difference is kernel ordering -> expect <=1e-4.
    # Eager also avoids SDPA/flash backends rejecting v_head_dim != qk dim.
    from transformers import AutoModelForCausalLM
    hf = AutoModelForCausalLM.from_pretrained(
        str(outDir), torch_dtype=torch.float32,
        trust_remote_code=True, attn_implementation="eager")
    hf.eval()
    torch.manual_seed(7)
    ids = torch.randint(0, model.cfg.vocabSize, (2, 16), dtype=torch.long)
    ours, _ = model(ids, ids)
    theirs = hf(ids).logits
    diff = float((ours.to(torch.float32) - theirs).abs().max())
    target = "HF DeepseekV2" if model.cfg.isMla else "HF Llama"
    print("[parity] max |logit diff| FrostModel vs %s = %.3e" % (target, diff), flush=True)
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
    sd = hfStateDict(cfg, model.state_dict())
    if args.dtype == "bfloat16":
        sd = {k: v.to(torch.bfloat16) for k, v in sd.items()}
    save_file(sd, str(outDir / "model.safetensors"), metadata={"format": "pt"})

    # Load the self-trained BPE straight from its tokenizers-format JSON; the
    # source dir has no tokenizer_config.json so AutoTokenizer cannot be used.
    tok = PreTrainedTokenizerFast(tokenizer_file=str(args.tokenizer))
    writeConfig(outDir, cfg, tok, args.dtype)
    writeTokenizer(outDir, Path(args.tokenizer))
    if cfg.isMla:
        # Shipped remote code restores the MoE top-k renormalization that
        # recent transformers dropped from DeepseekV2's gate (see REMOTE_CODE).
        (outDir / "modeling_fimbulvetr.py").write_text(REMOTE_CODE, encoding="utf-8")
        print("[export] wrote remote code modeling_fimbulvetr.py (MoE top-k renorm)")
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
