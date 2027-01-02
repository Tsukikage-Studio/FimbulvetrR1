# -*- coding: utf-8 -*-
"""FrostMol model: LLaMA-style decoder-only (RMSNorm / rotate-half RoPE / GQA / SwiGLU / tied word embeddings).

Tensor layout is strictly aligned with the forward pass of the Fimbulvetr C++ engine:
  - no QKV bias, tied word embeddings (output.weight not exported)
  - optional per-head QK-RMSNorm (when `qkNorm=True`, applied to q/k before RoPE with ones-initialized
    weights, exported as attn_q_norm / attn_k_norm together with frostmol.attention.qk_norm=1)
  - RoPE: rotate_half form, theta from ropeTheta
  - attention scale 1/sqrt(headDim), GQA grouped as h -> h // nRep
"""
import math
from dataclasses import asdict, dataclass
from typing import cast

from typing_extensions import override

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint

# SDPA gained the fused GQA path (enable_gqa kwarg) in torch 2.5; detect it
# once at import time so attention can skip materializing repeated K/V copies.
try:
    _sdpaEnableGqa = tuple(
        int(part) for part in torch.__version__.split("+")[0].split(".")[:2]
    ) >= (2, 5)
except ValueError:
    # Unparseable dev/rc version string -> stay on the safe explicit path.
    _sdpaEnableGqa = False


@dataclass
class ModelConfig:
    vocabSize: int = 32000
    nLayer: int = 12
    nEmbd: int = 768
    nHead: int = 12
    nHeadKv: int = 4
    nFfn: int = 2560
    ctxLen: int = 2048
    ropeTheta: float = 10000.0
    rmsEps: float = 1e-6
    qkNorm: bool = False
    # fimbulvetr hybrid stack (P2): when kvLoraRank > 0 the attention switches
    # to MLA (q/k compressed through low-rank latents, partial RoPE on the
    # rope segment, per-head v of independent dim); when nExpert > 1 the FFN
    # switches to fine-grained top-k MoE with shared experts. The math mirrors
    # the engine's mixMla / ffnMoe and bench/parity.py forwardFimbulvetr.
    qLoraRank: int = 0
    kvLoraRank: int = 0
    qkHeadDim: int = 0  # qk head dim = qk_nope + rope segment (0 = dense nEmbd // nHead)
    qkRopeDim: int = 0  # rope segment length inside qkHeadDim
    vHeadDim: int = 0   # per-head value dim (0 = qkHeadDim)
    nExpert: int = 0
    nExpertUsed: int = 0
    nExpertShared: int = 0
    nFfnExpert: int = 0
    leadingDenseBlocks: int = 0

    @property
    def headDim(self):
        return self.qkHeadDim if self.qkHeadDim > 0 else self.nEmbd // self.nHead

    @property
    def isMla(self):
        return self.kvLoraRank > 0

    @property
    def isMoe(self):
        return self.nExpert > 1

    def toDict(self):
        return asdict(self)


# Named model sizes selected by train.py --preset. Add new presets here so the
# training and export scripts share one definition of each architecture.
PRESETS = {
    "default": ModelConfig(),
    # Deep and narrow 300M tier: deeper stack with QK-RMSNorm for stability
    # (the Fimbulvetr engine already loads attn_q_norm/attn_k_norm).
    "300m-deep": ModelConfig(nLayer=32, nEmbd=768, nHead=12, nHeadKv=4, nFfn=3072, ctxLen=2048, qkNorm=True),
    # S2.1 winner: default 114M shape + per-head QK-RMSNorm (30M-token screen
    # fixed-window NLL 5.4889 vs 5.5540 qkNorm=false mean, > 2 sigma).
    "114m-qknorm": ModelConfig(qkNorm=True),
    # S2.3 locked recipe: 114M shape + QK-RMSNorm + RoPE theta 100k.
    "114m-s2": ModelConfig(qkNorm=True, ropeTheta=100000.0),
    # S2.4 shape scan candidates (all <= 114.3M, QK-RMSNorm + theta 100k):
    # GQA variants keep the 114M stack and shrink KV heads.
    "114m-kv2": ModelConfig(qkNorm=True, ropeTheta=100000.0, nHeadKv=2),
    "114m-kv1": ModelConfig(qkNorm=True, ropeTheta=100000.0, nHeadKv=1),
    # Narrower FFN at equal depth, wider FFN at one layer less (capacity held).
    "114m-ffn2048": ModelConfig(qkNorm=True, ropeTheta=100000.0, nFfn=2048),
    "114m-ffn2816-l11": ModelConfig(qkNorm=True, ropeTheta=100000.0, nLayer=11, nFfn=2816),
    # Depth/width extremes at equal KV (kv2): deeper-narrow vs shallower-wide.
    "114m-deep16": ModelConfig(qkNorm=True, ropeTheta=100000.0, nLayer=16, nEmbd=640, nHead=10, nHeadKv=2, nFfn=2304),
    "114m-wide10": ModelConfig(qkNorm=True, ropeTheta=100000.0, nLayer=10, nEmbd=896, nHead=14, nHeadKv=2, nFfn=2304),
    # P2: fimbulvetr hybrid stack presets. "fimbul-tiny" is the validation
    # shape for the export -> engine -> parity loop (mirrors makeTestGguf's
    # fimbulvetr fixture dims). The "fimbul-460m-*" pair is the dense-vs-MoE
    # A/B experiment (decision 2026-12-31: align by TOTAL params at ~460M,
    # MoE topology E=8 k=2 S=1, formal training scale, judged by val loss +
    # downstream evals + inference throughput). Both share the same MLA
    # skeleton; dense total 459.8M, MoE total ~455M / activated ~229M
    # (vocab 32000 assumed — re-tune nFfn/nFfnExpert if the final tokenizer
    # vocab differs). See the upgrade route doc, P2.
    "fimbul-tiny": ModelConfig(nLayer=2, nEmbd=64, nHead=4, nFfn=64, ctxLen=128,
                               qLoraRank=16, kvLoraRank=16, qkHeadDim=16, qkRopeDim=8, vHeadDim=16,
                               nExpert=4, nExpertUsed=2, nExpertShared=1, nFfnExpert=32,
                               leadingDenseBlocks=1),
    "fimbul-460m-dense": ModelConfig(nLayer=24, nEmbd=1024, nHead=16, nFfn=4672, ctxLen=2048,
                                     qLoraRank=512, kvLoraRank=512, qkHeadDim=64, qkRopeDim=32, vHeadDim=64,
                                     nExpert=0, nExpertUsed=0, nExpertShared=0, nFfnExpert=0,
                                     leadingDenseBlocks=0),
    "fimbul-460m-moe": ModelConfig(nLayer=24, nEmbd=1024, nHead=16, nFfn=4672, ctxLen=2048,
                                   qLoraRank=512, kvLoraRank=512, qkHeadDim=64, qkRopeDim=32, vHeadDim=64,
                                   nExpert=8, nExpertUsed=2, nExpertShared=1, nFfnExpert=512,
                                   leadingDenseBlocks=0),
}


def presetConfig(name):
    if name not in PRESETS:
        raise ValueError("未知 preset: %s（可选: %s）" % (name, ", ".join(sorted(PRESETS))))
    # Copy via toDict so callers cannot mutate the shared preset instance.
    return ModelConfig(**PRESETS[name].toDict())


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    @override
    def forward(self, x):
        xf = x.float()
        y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return y.type_as(x) * self.weight


def ropeCosSin(hd, ctxLen, theta):
    invFreq = 1.0 / (theta ** (torch.arange(0, hd, 2, dtype=torch.float32) / hd))
    t = torch.arange(ctxLen, dtype=torch.float32)
    freqs = torch.outer(t, invFreq)
    cos = freqs.cos().repeat(1, 2)  # [ctx, hd] paired with rotate_half
    sin = freqs.sin().repeat(1, 2)
    return cos, sin


def applyRope(x, cos, sin):
    # x: [B, H, T, hd]；cos/sin: [1, 1, T, hd]
    xf = x.float()
    half = x.shape[-1] // 2
    x1, x2 = xf[..., :half], xf[..., half:]
    rotated = torch.cat((-x2, x1), dim=-1)
    out = xf * cos + rotated * sin
    return out.type_as(x)


def _headRmsNorm(x, weight, eps):
    # Per-head QK-RMSNorm on the last (head_dim) axis; computed in fp32 so
    # bf16 activations keep a stable normalization denominator.
    xf = x.float()
    y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    return y.type_as(x) * weight


class Attention(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        hd = cfg.headDim
        self.nHead = cfg.nHead
        self.nHeadKv = cfg.nHeadKv
        self.hd = hd
        self.eps = cfg.rmsEps
        self.qkNorm = cfg.qkNorm
        self.qProj = nn.Linear(cfg.nEmbd, cfg.nHead * hd, bias=False)
        self.kProj = nn.Linear(cfg.nEmbd, cfg.nHeadKv * hd, bias=False)
        self.vProj = nn.Linear(cfg.nEmbd, cfg.nHeadKv * hd, bias=False)
        self.oProj = nn.Linear(cfg.nHead * hd, cfg.nEmbd, bias=False)
        if self.qkNorm:
            # Parameters exist only when enabled so existing checkpoints keep
            # loading with strict=True (missing keys would otherwise fail).
            self.qNorm = nn.Parameter(torch.ones(hd))
            self.kNorm = nn.Parameter(torch.ones(hd))

    @override
    def forward(self, x, cos, sin):
        b, t, _ = x.shape
        q = self.qProj(x).view(b, t, self.nHead, self.hd).transpose(1, 2)
        k = self.kProj(x).view(b, t, self.nHeadKv, self.hd).transpose(1, 2)
        v = self.vProj(x).view(b, t, self.nHeadKv, self.hd).transpose(1, 2)
        if self.qkNorm:
            q = _headRmsNorm(q, self.qNorm, self.eps)
            k = _headRmsNorm(k, self.kNorm, self.eps)
        q = applyRope(q, cos, sin)
        k = applyRope(k, cos, sin)
        nRep = self.nHead // self.nHeadKv
        if nRep > 1 and _sdpaEnableGqa:
            # Fused GQA (torch >= 2.5): SDPA broadcasts the KV heads
            # internally, so no explicit repeat_interleave copy of K/V is
            # allocated (saves memory traffic on every attention call).
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
        else:
            # Fallback for older torch: replicate each KV head nRep times
            # explicitly before the standard SDPA call.
            if nRep > 1:
                k = k.repeat_interleave(nRep, dim=1)
                v = v.repeat_interleave(nRep, dim=1)
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        y = y.transpose(1, 2).contiguous().view(b, t, self.nHead * self.hd)
        return self.oProj(y)


def applyRopeVec(x, cos, sin):
    # rotate-half RoPE on a raw [B, T, D] rope segment (MLA shared k_pe path).
    xf = x.float()
    half = x.shape[-1] // 2
    x1, x2 = xf[..., :half], xf[..., half:]
    rotated = torch.cat((-x2, x1), dim=-1)
    out = xf * cos + rotated * sin
    return out.type_as(x)


class MlaAttention(nn.Module):
    """Multi-head latent attention (P2, mirrors engine mixMla / parity reference):
    q = RMSNorm(x @ q_a) @ q_b; kv_a produces [c_kv | k_pe], c_kv is RMSNorm-ed
    and kv_b expands it into per-head [k_nope | v]; RoPE applies only to the
    rope segment of q and to the shared k_pe. Attention scale uses the full
    qk head dim."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        hd = cfg.qkHeadDim
        rope = cfg.qkRopeDim
        qkNope = hd - rope
        vhd = cfg.vHeadDim if cfg.vHeadDim > 0 else hd
        self.nHead = cfg.nHead
        self.hd = hd
        self.rope = rope
        self.qkNope = qkNope
        self.vhd = vhd
        self.qLora = cfg.qLoraRank
        self.kvLora = cfg.kvLoraRank
        self.eps = cfg.rmsEps
        self.scale = 1.0 / math.sqrt(hd)
        if cfg.qLoraRank > 0:
            self.qA = nn.Linear(cfg.nEmbd, cfg.qLoraRank, bias=False)
            self.qANorm = RMSNorm(cfg.qLoraRank, cfg.rmsEps)
            self.qB = nn.Linear(cfg.qLoraRank, cfg.nHead * hd, bias=False)
        else:
            self.qB = nn.Linear(cfg.nEmbd, cfg.nHead * hd, bias=False)
        self.kvA = nn.Linear(cfg.nEmbd, cfg.kvLoraRank + rope, bias=False)
        self.kvANorm = RMSNorm(cfg.kvLoraRank, cfg.rmsEps)
        self.kvB = nn.Linear(cfg.kvLoraRank, cfg.nHead * (qkNope + vhd), bias=False)
        self.oProj = nn.Linear(cfg.nHead * vhd, cfg.nEmbd, bias=False)

    @override
    def forward(self, x, cos, sin):
        b, t, _ = x.shape
        if self.qLora > 0:
            q = self.qB(self.qANorm(self.qA(x)))
        else:
            q = self.qB(x)
        # [b, H, t, hd]: rope applies to the rope segment per head.
        q = q.view(b, t, self.nHead, self.hd).transpose(1, 2)
        qNope = q[..., : self.qkNope]
        qPe = applyRope(q[..., self.qkNope:], cos, sin)
        kva = self.kvA(x)
        ckv = self.kvANorm(kva[..., : self.kvLora])
        kPe = applyRopeVec(kva[..., self.kvLora:], cos[:, 0, :, :], sin[:, 0, :, :])
        kvb = self.kvB(ckv).view(b, t, self.nHead, self.qkNope + self.vhd).transpose(1, 2)
        kNope = kvb[..., : self.qkNope]
        v = kvb[..., self.qkNope:]
        qf = torch.cat([qNope, qPe], dim=-1)                                               # [b, H, t, hd]
        kf = torch.cat([kNope, kPe.unsqueeze(1).expand(b, self.nHead, t, self.rope)], dim=-1)
        vf = v                                                                             # [b, H, t, vhd]
        if self.vhd == self.hd:
            # Fused SDPA path (same pattern as frostmol Attention): the 460M
            # preset has qkHeadDim == vHeadDim == 64, so the fused flash /
            # mem-efficient kernels apply — no [b, H, t, t] score tensor and
            # no per-step causal-mask rebuild. Softmax accumulates in fp32
            # internally, at least as stable as the manual fp32-softmax path
            # below.
            y = F.scaled_dot_product_attention(qf, kf, vf, scale=self.scale, is_causal=True)
        else:
            # Manual fallback for mixed q/k and v head dims (SDPA cannot mix
            # them). Causal mask. Scores and probabilities run in the
            # activation dtype (bf16 under autocast) to keep the
            # [b, H, t, t] tensors small; softmax normalization is computed
            # in fp32 (probs cast back), which is required for stable 460M
            # pretraining at long contexts. On the fp32 CPU path this is
            # identical to the plain fp32 computation.
            scores = (qf @ kf.transpose(-1, -2)) * self.scale
            mask = torch.triu(torch.ones(t, t, dtype=torch.bool, device=x.device), diagonal=1)
            scores = scores.masked_fill(mask, float("-inf"))
            probs = torch.softmax(scores.float(), dim=-1).to(scores.dtype)
            y = probs @ vf                                                               # [b, H, t, vhd]
        y = y.transpose(1, 2).contiguous().view(b, t, self.nHead * self.vhd)
        return self.oProj(y.type_as(x))


class FeedForward(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.gateProj = nn.Linear(cfg.nEmbd, cfg.nFfn, bias=False)
        self.upProj = nn.Linear(cfg.nEmbd, cfg.nFfn, bias=False)
        self.downProj = nn.Linear(cfg.nFfn, cfg.nEmbd, bias=False)

    @override
    def forward(self, x):
        return self.downProj(F.silu(self.gateProj(x)) * self.upProj(x))


class MoEFeedForward(nn.Module):
    """Fine-grained top-k MoE with shared experts (P2, mirrors engine ffnMoe /
    parity reference): router softmax over all experts, keep top-k, renormalize
    the selected weights to sum to 1; selected experts accumulate in
    score-descending order; shared experts always contribute with weight 1."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        d = cfg.nEmbd
        ffnE = cfg.nFfnExpert
        self.nExp = cfg.nExpert
        self.k = cfg.nExpertUsed
        self.d = d
        self.ffnE = ffnE
        self.nShared = cfg.nExpertShared
        self.router = nn.Linear(d, cfg.nExpert, bias=False)
        # Expert weights stored expert-major [E, out, in] so the GGUF export
        # maps them 1:1 onto the engine's 3D [in, out, nExpert] tensors.
        self.gateW = nn.Parameter(torch.empty(cfg.nExpert, ffnE, d))
        self.upW = nn.Parameter(torch.empty(cfg.nExpert, ffnE, d))
        self.downW = nn.Parameter(torch.empty(cfg.nExpert, d, ffnE))
        if self.nShared > 0:
            self.sharedGate = nn.Linear(d, ffnE, bias=False)
            self.sharedUp = nn.Linear(d, ffnE, bias=False)
            self.sharedDown = nn.Linear(ffnE, d, bias=False)

    @override
    def forward(self, x):
        b, t, d = x.shape
        # Expert matmuls run in the activation dtype (bf16 under autocast) so
        # training does not force fp32 batched GEMMs over all experts; the
        # fp32 CPU path is unchanged. Router softmax stays fp32 (tiny).
        x2 = x.reshape(b * t, d)
        probs = torch.softmax(self.router(x).reshape(b * t, self.nExp).float(), dim=-1)
        topv, topi = torch.topk(probs, self.k, dim=-1)
        wsel = topv / topv.sum(-1, keepdim=True)
        # Batched over all experts: [n, E, ffnE] activations, [n, E, d] outputs.
        g = torch.einsum("nd,efd->nef", x2, self.gateW)
        u = torch.einsum("nd,efd->nef", x2, self.upW)
        act = F.silu(g) * u
        y = torch.einsum("nef,edf->ned", act, self.downW)
        out = torch.zeros(b * t, d, dtype=y.dtype, device=x.device)
        for j in range(self.k):
            # Selected experts accumulate in score-descending order (matches
            # the engine's deterministic top-k order).
            idx = topi[:, j]
            out += wsel.to(y.dtype)[:, j: j + 1] * y[torch.arange(b * t), idx]
        if self.nShared > 0:
            xs = x.reshape(b * t, d)
            out += self.sharedDown(F.silu(self.sharedGate(xs)) * self.sharedUp(xs))
        return out.view(b, t, d).type_as(x)


class Block(nn.Module):
    gradCheckpoint: bool

    def __init__(self, cfg: ModelConfig, index: int = 0):
        super().__init__()
        self.attnNorm = RMSNorm(cfg.nEmbd, cfg.rmsEps)
        self.attn = MlaAttention(cfg) if cfg.isMla else Attention(cfg)
        self.ffnNorm = RMSNorm(cfg.nEmbd, cfg.rmsEps)
        # leadingDenseBlocks: the first N layers keep the dense FFN tensors
        # (engine: fimbulvetr.leading_dense_block_count).
        useMoe = cfg.isMoe and index >= cfg.leadingDenseBlocks
        self.ffn = MoEFeedForward(cfg) if useMoe else FeedForward(cfg)
        # Optional activation checkpointing (set by train.py --gradCheckpoint):
        # trades ~30% recompute for per-layer score-tensor memory during
        # backward, which is what bounds seqLen*batch on 16GB GPUs.
        self.gradCheckpoint = False

    def _forward(self, x, cos, sin):
        x = x + self.attn(self.attnNorm(x), cos, sin)
        x = x + self.ffn(self.ffnNorm(x))
        return x

    @override
    def forward(self, x, cos, sin):
        if self.gradCheckpoint and torch.is_grad_enabled():
            return torch.utils.checkpoint.checkpoint(
                self._forward, x, cos, sin, use_reentrant=False)
        return self._forward(x, cos, sin)


class FrostModel(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.tokEmbd = nn.Embedding(cfg.vocabSize, cfg.nEmbd)
        self.blocks = nn.ModuleList([Block(cfg, i) for i in range(cfg.nLayer)])
        self.norm = RMSNorm(cfg.nEmbd, cfg.rmsEps)
        self.lmHead = nn.Linear(cfg.nEmbd, cfg.vocabSize, bias=False)
        self.lmHead.weight = self.tokEmbd.weight  # tied word embeddings
        self.apply(self._initWeights)
        for name, p in self.named_parameters():
            if name.endswith("oProj.weight") or name.endswith("downProj.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * cfg.nLayer))
        if cfg.isMoe:
            # Raw expert parameters are not nn.Linear, so _initWeights skips
            # them; init here (down scaled like the dense downProj).
            for name, p in self.named_parameters():
                if name.endswith("gateW") or name.endswith("upW"):
                    nn.init.normal_(p, mean=0.0, std=0.02)
                elif name.endswith("downW"):
                    nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * cfg.nLayer))
        ropeDimForTables = cfg.qkRopeDim if cfg.isMla else cfg.headDim
        cos, sin = ropeCosSin(ropeDimForTables, cfg.ctxLen, cfg.ropeTheta)
        self.register_buffer("ropeCos", cos, persistent=False)
        self.register_buffer("ropeSin", sin, persistent=False)

    @staticmethod
    def _initWeights(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def numParams(self):
        seen = set()
        total = 0
        for p in self.parameters():
            if id(p) not in seen:
                seen.add(id(p))
                total += p.numel()
        return total

    @override
    def forward(self, inputIds, targets=None):
        _, t = inputIds.shape
        if t > self.cfg.ctxLen:
            raise ValueError("序列长度 %d 超过上下文 %d" % (t, self.cfg.ctxLen))
        cos = cast(torch.Tensor, self.ropeCos)[:t].to(inputIds.device, torch.float32)[None, None, :, :]
        sin = cast(torch.Tensor, self.ropeSin)[:t].to(inputIds.device, torch.float32)[None, None, :, :]
        x = self.tokEmbd(inputIds)
        for blk in self.blocks:
            x = blk(x, cos, sin)
        x = self.norm(x)
        logits = self.lmHead(x)
        if targets is None:
            return logits
        loss = F.cross_entropy(logits.float().view(-1, logits.size(-1)), targets.reshape(-1))
        return logits, loss


def loadCkptModel(path, mapLocation="cpu"):
    ck = torch.load(path, map_location=mapLocation, weights_only=False)
    cfg = ModelConfig(**ck["config"])
    model = FrostModel(cfg)
    model.load_state_dict(ck["model"], strict=True)
    return model, cfg, ck
