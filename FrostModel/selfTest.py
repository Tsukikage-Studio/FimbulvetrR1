# -*- coding: utf-8 -*-
"""GPU-free, dependency-free self test: verifies pretokenization regex equivalence with the C++ logic and that the model can forward/backward."""
import random
import sys
from pathlib import Path
from typing import cast

sys.path.insert(0, str(Path(__file__).resolve().parent))
from src import tok as tokUtil


def testPretok():
    samples = [
        "Hello, world!", "你好，世界。", "  hello   world  ", "a  b   c", "123 abc 456",
        "line1\nline2\n\n", "abc  \n  def", "\t\tfoo\n\r\n bar",
        "中文混 English，含 123 和符号！@#￥%……", "trailing spaces   ", "   ", "\n",
        " \n", "a\u3000b\u3000\u3000c", "a\u00a0b", "x\r\ny\r\n\r\n",
        "emoji 😀😀 test", "!@#$%^&*()_+-=[]{}|;':\",./<>?`~", "a!b", " ab", "  !ab",
        "9 9 99", "中文 中文\n\n中文  中文", "....\n....\n", "\x01\x02abc\x7f",
    ]
    alphabet = list("abAB09 !\t\n\r,.，。中文字😀\u3000\u00a0") + ["\x01", "\x7f", "Z"]
    random.seed(7)
    for _ in range(3000):
        samples.append("".join(random.choice(alphabet) for _ in range(random.randint(1, 40))))
    bad = 0
    for s in samples:
        if tokUtil.mirrorPieces(s) != tokUtil.regexPieces(s):
            bad += 1
            if bad <= 3:
                print("  MISMATCH", repr(s))
    print("[selfTest] pretok regex vs C++ mirror: %d samples, %d mismatches" % (len(samples), bad))
    return bad == 0


def testModel():
    try:
        import torch
    except Exception as e:
        print("[selfTest] torch 未安装，跳过模型前向检查 (%s)" % e)
        return True
    from src.model import FrostModel, ModelConfig

    full = FrostModel(ModelConfig())
    print("[selfTest] default config params: %.2fM (tied embed)" % (full.numParams() / 1e6))

    tiny = ModelConfig(vocabSize=128, nLayer=2, nEmbd=64, nHead=4, nHeadKv=2, nFfn=256, ctxLen=32)
    m = FrostModel(tiny)
    x = torch.randint(0, 128, (2, 16))
    y = torch.randint(0, 128, (2, 16))
    _, loss = m(x, y)
    loss.backward()
    ok = bool(torch.isfinite(loss))
    # one overfit step: loss should decrease
    opt = torch.optim.AdamW(m.parameters(), lr=1e-2)
    l0 = float(loss)
    for _ in range(8):
        opt.zero_grad()
        _, l = m(x, y)
        l.backward()
        opt.step()
    l1 = float(m(x, y)[1])
    print("[selfTest] tiny forward/backward: loss %.4f -> %.4f ok=%s" % (l0, l1, ok and l1 < l0))
    return ok and l1 < l0


def testDataPipeline():
    """Data pipeline unit check: clean / quality gate / exact + MinHash dedup."""
    from src.quality import QualityConfig, cleanText, checkQuality, docDigest, valBucket
    from src.dedup import ExactDedup, MinHashDeduper

    cfg = QualityConfig()
    ok = True
    cleaned, bad = cleanText("第一段\r\n第二段\x07\u200b  结尾  ")
    ok &= "第" in cleaned and "\x07" not in cleaned and "\u200b" not in cleaned and "\r" not in cleaned
    ok &= bad > 0 and checkQuality("太短", 0.0, cfg) == "too_short"
    ok &= checkQuality("This is an English document with enough length to pass the size gate.", 0.0, cfg) == "low_cjk"
    ok &= checkQuality("这是一行重复的内容。\n" * 10 + "结束行。", 0.0, cfg) == "repeated_lines"
    ok &= checkQuality("这是一段完全重复的文字内容" * 30, 0.0, cfg) == "repetitive"
    ok &= checkQuality("😀" * 120 + "正常中文内容" * 10, 0.0, cfg) == "junk_heavy"

    zh = "这是一段正常的中文新闻内容，用来测试去重逻辑是否生效。" * 3
    d = docDigest(zh)
    ok &= len(d) == 16 and d == docDigest(zh) and 0 <= valBucket(d) <= 65535
    ex = ExactDedup()
    ok &= not ex.contains(d) and not ex.contains(d)
    ex.add(d)
    ok &= ex.contains(d)

    mh = MinHashDeduper(k=32, bands=8, threshold=0.8)
    sigA = mh.signature(zh)
    ok &= not mh.isDuplicate(sigA)
    mh.add(sigA)
    ok &= mh.isDuplicate(mh.signature(zh))
    near = zh[:50] + "改" + zh[51:120] + "变" + zh[121:]
    ok &= mh.isDuplicate(mh.signature(near))
    other = "完全不同主题的文本，讲述天文观测与望远镜历史及光学原理，以及反射折射结构的差异。" * 4
    ok &= not mh.isDuplicate(mh.signature(other))
    print("[selfTest] data pipeline (clean/quality/dedup/minhash): %s" % ("PASS" if ok else "FAIL"))
    return ok


def testDpo():
    try:
        import torch
    except Exception as e:
        print("[selfTest] torch not installed, skipping DPO check (%s)" % e)
        return True
    import copy
    import math
    from src.model import FrostModel, ModelConfig
    from dpo import makePrefBatch, sequenceLogProbs, dpoLoss

    # Analytic check: chosen advantage +2, rejected advantage 0, beta=1 ->
    # loss = -log sigmoid(2), margin = 2, preference accuracy = 1.
    piC = torch.tensor([2.0])
    piR = torch.tensor([0.0])
    refC = torch.tensor([0.0])
    refR = torch.tensor([0.0])
    loss, margins, acc = dpoLoss(piC, piR, refC, refR, beta=1.0)
    ok = abs(float(loss) - 0.126928) < 1e-4
    ok &= abs(float(margins) - 2.0) < 1e-6 and float(acc) == 1.0

    cfg = ModelConfig(vocabSize=64, nLayer=2, nEmbd=32, nHead=2, nHeadKv=1, nFfn=64, ctxLen=64)
    torch.manual_seed(0)
    policy = FrostModel(cfg)
    ref = copy.deepcopy(policy)
    ref.requires_grad_(False)
    ref.eval()
    exs = [
        ([4, 5, 6, 7], [8, 9, 10, 11], [12, 13, 14]),
        ([4, 15, 16, 17, 18], [19, 20, 21], [22, 23, 24, 25]),
    ]
    x, y = makePrefBatch(exs, [0, 1], padId=0)
    ok &= tuple(x.shape) == (4, 64) and tuple(y.shape) == (4, 64)
    ok &= int((y != -100).sum()) == sum(len(c) + len(r) for _, c, r in exs)

    opt = torch.optim.AdamW(policy.parameters(), lr=1e-2)
    l0 = None
    l1 = None
    for step in range(15):
        with torch.no_grad():
            refLp = sequenceLogProbs(ref(x), y)
        piLp = sequenceLogProbs(policy(x), y)
        b = 2
        loss, margins, acc = dpoLoss(piLp[:b], piLp[b:], refLp[:b], refLp[b:], beta=0.1)
        if step == 0:
            l0 = float(loss.detach())
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        refLp = sequenceLogProbs(ref(x), y)
        piLp = sequenceLogProbs(policy(x), y)
        loss, margins, acc = dpoLoss(piLp[:2], piLp[2:], refLp[:2], refLp[2:], beta=0.1)
        l1 = float(loss)
    ok &= l0 is not None and math.isfinite(l0) and math.isfinite(l1) and l1 < l0
    print("[selfTest] dpo (loss %.4f -> %.4f): %s" % (l0, l1, "PASS" if ok else "FAIL"))
    return ok


def testQkNorm():
    from src.model import Attention, Block
    try:
        import torch
    except Exception as e:
        print("[selfTest] torch not installed, skipping QK-Norm check (%s)" % e)
        return True
    from src.model import FrostModel, ModelConfig, presetConfig

    cfg = presetConfig("300m-deep")
    ok = bool(cfg.qkNorm) and (cfg.nLayer, cfg.nEmbd, cfg.nHead, cfg.nHeadKv, cfg.nFfn) == (32, 768, 12, 4, 3072)
    # Analytic parameter count (tied embeddings) so CI does not allocate a
    # 300M model just to check the preset shape.
    hd = cfg.headDim
    attn = cfg.nEmbd * cfg.nHead * hd + 2 * cfg.nEmbd * cfg.nHeadKv * hd + cfg.nHead * hd * cfg.nEmbd
    ffn = 3 * cfg.nEmbd * cfg.nFfn
    norms = 2 * cfg.nEmbd + 2 * hd
    total = cfg.vocabSize * cfg.nEmbd + cfg.nLayer * (attn + ffn + norms) + cfg.nEmbd
    ok &= total == 301454080

    tinyCfg = ModelConfig(vocabSize=128, nLayer=2, nEmbd=64, nHead=4, nHeadKv=2, nFfn=128, ctxLen=32, qkNorm=True)
    m = FrostModel(tinyCfg)
    sd = m.state_dict()
    ok &= "blocks.0.attn.qNorm" in sd and "blocks.0.attn.kNorm" in sd
    attn = cast(Attention, cast(Block, m.blocks[0]).attn)
    x = torch.randint(0, 128, (2, 16))
    y = torch.randint(0, 128, (2, 16))
    _, loss = m(x, y)
    loss.backward()
    ok &= bool(torch.isfinite(loss)) and attn.qNorm.grad is not None
    # The norm weight must actually participate in the forward graph.
    with torch.no_grad():
        before = m(x)
        attn.qNorm.zero_()
        after = m(x)
    ok &= float((before - after).abs().max()) > 1e-4
    print("[selfTest] qk-norm + 300m-deep preset (params %.2fM): %s" % (total / 1e6, "PASS" if ok else "FAIL"))
    return ok


def testFimbulvetr():
    """P2: fimbulvetr hybrid stack (MLA + fine-grained MoE) numeric check.

    Runs the torch model in float64 against an fp64 numpy mirror of the
    engine/parity math (parity.forwardFimbulvetr), plus forward/backward and
    an analytic parameter-count cross-check."""
    try:
        import torch
    except Exception as e:
        print("[selfTest] torch not installed, skipping fimbulvetr check (%s)" % e)
        return True
    import numpy as np
    from src.model import Block, FrostModel, MoEFeedForward, ModelConfig, presetConfig

    base = presetConfig("fimbul-tiny").toDict()
    base["vocabSize"] = 128
    cfg = ModelConfig(**base)
    torch.manual_seed(0)
    m = FrostModel(cfg).double()
    m.eval()

    # Analytic parameter count (tied embeddings) vs the module tree.
    d, H = cfg.nEmbd, cfg.nHead
    hd, rope = cfg.qkHeadDim, cfg.qkRopeDim
    qkNope, vhd = hd - rope, cfg.vHeadDim
    nExp, k, ffnE, nShared = cfg.nExpert, cfg.nExpertUsed, cfg.nFfnExpert, cfg.nExpertShared
    attn = (d * cfg.qLoraRank + cfg.qLoraRank + cfg.qLoraRank * H * hd
            + d * (cfg.kvLoraRank + rope) + cfg.kvLoraRank
            + cfg.kvLoraRank * H * (qkNope + vhd) + H * vhd * d)
    ffnDense = 3 * d * cfg.nFfn
    ffnMoe = d * nExp + 3 * nExp * ffnE * d + (3 * d * ffnE if nShared else 0)
    nDense = cfg.leadingDenseBlocks
    total = (cfg.vocabSize * d + d + cfg.nLayer * (2 * d + attn)
             + nDense * ffnDense + (cfg.nLayer - nDense) * ffnMoe)
    ok = total == m.numParams()

    # fp64 torch forward vs fp64 numpy mirror of the engine math.
    T = 12
    ids = np.arange(T) % cfg.vocabSize
    with torch.no_grad():
        logitsTorch = m(torch.tensor(ids)[None]).double()[0][-1].numpy()
    sd = {kk: v.numpy() for kk, v in m.state_dict().items()}
    eps = cfg.rmsEps

    def rmsnorm(x, w):
        return x / np.sqrt((x * x).mean(-1, keepdims=True) + eps) * w

    def ropeTables(dim, ctx, theta):
        # Half-length cos/sin tables mirroring parity.ropeTables / the engine:
        # freq exponent 2i/dim for i < dim/2, applied by pairing x0[i], x1[i].
        half = dim // 2
        inv = 1.0 / (theta ** (2.0 * np.arange(half, dtype=np.float64) / dim))
        f = np.outer(np.arange(ctx, dtype=np.float64), inv)
        return np.cos(f), np.sin(f)

    cosFull, sinFull = ropeTables(rope, cfg.ctxLen, cfg.ropeTheta)
    cos, sin = cosFull[:T], sinFull[:T]

    def applyRope(x, cos, sin):
        # x: [..., T, ropeDim] with leading axes broadcast over the cos/sin
        # tables; rotate-half pairing x0[i] / x1[i] at frequency i.
        half = x.shape[-1] // 2
        x0, x1 = x[..., :half], x[..., half:]
        c = cos.reshape(cos.shape + (1,) * (x.ndim - cos.ndim - 1))
        s = sin.reshape(sin.shape + (1,) * (x.ndim - sin.ndim - 1))
        out = np.empty_like(x)
        out[..., :half] = x0 * c - x1 * s
        out[..., half:] = x0 * s + x1 * c
        return out

    scale = 1.0 / np.sqrt(hd)
    x = sd["tokEmbd.weight"][ids].astype(np.float64)
    for l in range(cfg.nLayer):
        s = "blocks.%d." % l
        a = s + "attn."
        h = rmsnorm(x, sd[s + "attnNorm.weight"])
        q = rmsnorm(h @ sd[a + "qA.weight"].T, sd[a + "qANorm.weight"]) @ sd[a + "qB.weight"].T
        q = q.reshape(T, H, hd)
        qNope, qPe = q[..., :qkNope], applyRope(q[..., qkNope:], cos[:, None, :], sin[:, None, :])
        kva = h @ sd[a + "kvA.weight"].T
        ckv = rmsnorm(kva[:, : cfg.kvLoraRank], sd[a + "kvANorm.weight"])
        kPe = applyRope(kva[:, cfg.kvLoraRank:], cos, sin)
        kvb = (ckv @ sd[a + "kvB.weight"].T).reshape(T, H, qkNope + vhd)
        kNope, v = kvb[..., :qkNope], kvb[..., qkNope:]
        scores = (np.einsum("thd,jhd->htj", qNope, kNope)
                  + np.einsum("thd,jd->htj", qPe, kPe)).astype(np.float64) * scale
        mask = np.triu(np.ones((T, T), dtype=bool), 1)
        scores = np.where(mask[None, :, :], np.float64(-1e30), scores)
        scores = scores - scores.max(-1, keepdims=True)
        probs = np.exp(scores) / np.exp(scores).sum(-1, keepdims=True)
        attv = np.einsum("htj,jhd->thd", probs, v).reshape(T, H * vhd)
        x = x + attv @ sd[a + "oProj.weight"].T
        h2 = rmsnorm(x, sd[s + "ffnNorm.weight"])
        f = s + "ffn."
        if l < cfg.leadingDenseBlocks:
            def swiglu(g, u):
                return g / (1 + np.exp(-g)) * u

            act = swiglu(h2 @ sd[f + "gateProj.weight"].T, h2 @ sd[f + "upProj.weight"].T)
            x = x + act @ sd[f + "downProj.weight"].T
        else:
            pr = np.exp((h2 @ sd[f + "router.weight"].T).astype(np.float64)
                        - (h2 @ sd[f + "router.weight"].T).max(-1, keepdims=True))
            pr = pr / pr.sum(-1, keepdims=True)
            idx = np.argsort(-pr, axis=-1, kind="stable")[:, :k]
            ffnOut = np.zeros((T, d))
            for tt in range(T):
                wsel = pr[tt, idx[tt]]
                wsel = wsel / wsel.sum()
                acc = np.zeros(d)
                for j in range(k):
                    e = int(idx[tt, j])
                    ge = h2[tt] @ sd[f + "gateW"][e].T
                    ue = h2[tt] @ sd[f + "upW"][e].T
                    acc = acc + wsel[j] * ((ge / (1 + np.exp(-ge)) * ue) @ sd[f + "downW"][e].T)
                if nShared:
                    ge = h2[tt] @ sd[f + "sharedGate.weight"].T
                    ue = h2[tt] @ sd[f + "sharedUp.weight"].T
                    acc = acc + (ge / (1 + np.exp(-ge)) * ue) @ sd[f + "sharedDown.weight"].T
                ffnOut[tt] = acc
            x = x + ffnOut
    h = rmsnorm(x[-1:], sd["norm.weight"])
    logitsRef = h @ sd["tokEmbd.weight"].T
    diff = float(np.abs(logitsTorch - logitsRef).max())
    ok &= diff < 1e-6 and bool(np.isfinite(logitsTorch).all())

    # Forward/backward: loss finite and expert weights receive gradients.
    m2 = FrostModel(cfg)
    xt = torch.randint(0, cfg.vocabSize, (2, 8))
    yt = torch.randint(0, cfg.vocabSize, (2, 8))
    _, loss = m2(xt, yt)
    loss.backward()
    ffn = cast(MoEFeedForward, cast(Block, m2.blocks[-1]).ffn)
    ok &= bool(torch.isfinite(loss)) and ffn.downW.grad is not None
    print("[selfTest] fimbulvetr MLA+MoE (fp64 diff %.2e, params %.3fM): %s" % (
        diff, m.numParams() / 1e6, "PASS" if ok else "FAIL"))
    return bool(ok)


if __name__ == "__main__":
    ok1 = testPretok()
    ok2 = testDataPipeline()
    ok3 = testModel()
    ok4 = testDpo()
    ok5 = testQkNorm()
    ok6 = testFimbulvetr()
    allOk = ok1 and ok2 and ok3 and ok4 and ok5 and ok6
    print("[selfTest] RESULT:", "PASS" if allOk else "FAIL")
    sys.exit(0 if allOk else 1)
