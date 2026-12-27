# -*- coding: utf-8 -*-
"""无需 GPU / 第三方依赖的自检：校验预分词正则与 C++ 逻辑等价、模型可前向反传。"""
import random
import sys
from pathlib import Path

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
    # 过拟合一步：loss 应下降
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
    ok &= math.isfinite(l0) and math.isfinite(l1) and l1 < l0
    print("[selfTest] dpo (loss %.4f -> %.4f): %s" % (l0, l1, "PASS" if ok else "FAIL"))
    return ok


def testQkNorm():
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
    x = torch.randint(0, 128, (2, 16))
    y = torch.randint(0, 128, (2, 16))
    _, loss = m(x, y)
    loss.backward()
    ok &= bool(torch.isfinite(loss)) and m.blocks[0].attn.qNorm.grad is not None
    # The norm weight must actually participate in the forward graph.
    with torch.no_grad():
        before = m(x)
        m.blocks[0].attn.qNorm.zero_()
        after = m(x)
    ok &= float((before - after).abs().max()) > 1e-4
    print("[selfTest] qk-norm + 300m-deep preset (params %.2fM): %s" % (total / 1e6, "PASS" if ok else "FAIL"))
    return ok


if __name__ == "__main__":
    ok1 = testPretok()
    ok2 = testDataPipeline()
    ok3 = testModel()
    ok4 = testDpo()
    ok5 = testQkNorm()
    allOk = ok1 and ok2 and ok3 and ok4 and ok5
    print("[selfTest] RESULT:", "PASS" if allOk else "FAIL")
    sys.exit(0 if allOk else 1)
