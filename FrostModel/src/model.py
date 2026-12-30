# -*- coding: utf-8 -*-
"""FrostMol 模型：LLaMA 风格 decoder-only（RMSNorm / rotate-half RoPE / GQA / SwiGLU / 共享词嵌入）。

张量布局与 Fimbulvetr C++ 引擎的前向严格对齐：
  - 无 QKV bias、tie word embeddings（不导出 output.weight）
  - 可选 per-head QK-RMSNorm（`qkNorm=True` 时在 RoPE 之前作用于 q/k，权重 ones 初始化，
    导出为 attn_q_norm / attn_k_norm 并与 frostmol.attention.qk_norm=1 配套）
  - RoPE: rotate_half 形式，theta 取 ropeTheta
  - 注意力缩放 1/sqrt(headDim)，GQA 按 h -> h // nRep 分组
"""
import math
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

# SDPA gained the fused GQA path (enable_gqa kwarg) in torch 2.5; detect it
# once at import time so attention can skip materializing repeated K/V copies.
try:
    _SDPA_ENABLE_GQA = tuple(
        int(part) for part in torch.__version__.split("+")[0].split(".")[:2]
    ) >= (2, 5)
except ValueError:
    # Unparseable dev/rc version string -> stay on the safe explicit path.
    _SDPA_ENABLE_GQA = False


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

    @property
    def headDim(self):
        return self.nEmbd // self.nHead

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

    def forward(self, x):
        xf = x.float()
        y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return y.type_as(x) * self.weight


def ropeCosSin(hd, ctxLen, theta):
    invFreq = 1.0 / (theta ** (torch.arange(0, hd, 2, dtype=torch.float32) / hd))
    t = torch.arange(ctxLen, dtype=torch.float32)
    freqs = torch.outer(t, invFreq)
    cos = freqs.cos().repeat(1, 2)  # [ctx, hd] 与 rotate_half 配对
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
        if nRep > 1 and _SDPA_ENABLE_GQA:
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


class FeedForward(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.gateProj = nn.Linear(cfg.nEmbd, cfg.nFfn, bias=False)
        self.upProj = nn.Linear(cfg.nEmbd, cfg.nFfn, bias=False)
        self.downProj = nn.Linear(cfg.nFfn, cfg.nEmbd, bias=False)

    def forward(self, x):
        return self.downProj(F.silu(self.gateProj(x)) * self.upProj(x))


class Block(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.attnNorm = RMSNorm(cfg.nEmbd, cfg.rmsEps)
        self.attn = Attention(cfg)
        self.ffnNorm = RMSNorm(cfg.nEmbd, cfg.rmsEps)
        self.ffn = FeedForward(cfg)

    def forward(self, x, cos, sin):
        x = x + self.attn(self.attnNorm(x), cos, sin)
        x = x + self.ffn(self.ffnNorm(x))
        return x


class FrostModel(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.tokEmbd = nn.Embedding(cfg.vocabSize, cfg.nEmbd)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.nLayer)])
        self.norm = RMSNorm(cfg.nEmbd, cfg.rmsEps)
        self.lmHead = nn.Linear(cfg.nEmbd, cfg.vocabSize, bias=False)
        self.lmHead.weight = self.tokEmbd.weight  # 共享词嵌入
        self.apply(self._initWeights)
        for name, p in self.named_parameters():
            if name.endswith("oProj.weight") or name.endswith("downProj.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * cfg.nLayer))
        cos, sin = ropeCosSin(cfg.headDim, cfg.ctxLen, cfg.ropeTheta)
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

    def forward(self, inputIds, targets=None):
        b, t = inputIds.shape
        if t > self.cfg.ctxLen:
            raise ValueError("序列长度 %d 超过上下文 %d" % (t, self.cfg.ctxLen))
        cos = self.ropeCos[:t].to(inputIds.device, torch.float32)[None, None, :, :]
        sin = self.ropeSin[:t].to(inputIds.device, torch.float32)[None, None, :, :]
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
