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


if __name__ == "__main__":
    ok1 = testPretok()
    ok2 = testModel()
    print("[selfTest] RESULT:", "PASS" if (ok1 and ok2) else "FAIL")
    sys.exit(0 if (ok1 and ok2) else 1)
