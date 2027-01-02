# -*- coding: utf-8 -*-
"""FrostMol tokenizer utilities: pretokenization regex aligned with the Fimbulvetr C++ Tokenizer + BPE training/export."""
import json
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from tokenizers import Tokenizer

SPECIAL_TOKENS = ["<|endoftext|>", "<|im_start|>", "<|im_end|>"]


def buildByteMap():
    """GPT-2 byte map, exactly identical to Fimbulvetr tokenizer.cpp buildByteMap."""
    bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: c for b, c in zip(bs, cs)}


B2U = buildByteMap()
U2B = {chr(c): b for b, c in B2U.items()}


def tokenStrToUtf8(t: str) -> str:
    return bytes(U2B[ch] for ch in t).decode("utf-8", "replace")


# Pretokenization regex (branch-by-branch aligned with Fimbulvetr C++ encodeSegment).
# The C++ side cannot use Unicode regex, so \p{L}/\p{N}/\s are approximated by common script
# blocks; both sides agree on common Chinese/English text and code characters.
PRETOK_PATTERN = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
    r"|[^\r\n\p{L}\p{N}]?\p{L}+"
    r"|\p{N}"
    r"| ?[^\s\p{L}\p{N}]+[\r\n]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)


def _isLetterApprox(c: int) -> bool:
    """Range approximation identical to tokenizer.cpp isLetterCp."""
    if (ord("a") <= c <= ord("z")) or (ord("A") <= c <= ord("Z")):
        return True
    if c < 0x80:
        return False
    if c in (0xAA, 0xB5, 0xBA):
        return True
    if 0x00C0 <= c <= 0x00D6 or 0x00D8 <= c <= 0x00F6 or 0x00F8 <= c <= 0x02AF:
        return True
    if 0x0370 <= c <= 0x03FF or 0x0400 <= c <= 0x052F:
        return True
    if 0x0590 <= c <= 0x05FF or 0x0600 <= c <= 0x06FF or 0x0900 <= c <= 0x097F or 0x0E00 <= c <= 0x0E7F:
        return True
    if 0x1100 <= c <= 0x11FF or 0x3040 <= c <= 0x309F or 0x30A0 <= c <= 0x30FF:
        return True
    if 0x3100 <= c <= 0x312F or 0x3130 <= c <= 0x318F:
        return True
    if 0x3400 <= c <= 0x4DBF or 0x4E00 <= c <= 0x9FFF or 0xAC00 <= c <= 0xD7AF or 0xF900 <= c <= 0xFAFF:
        return True
    if 0xFF21 <= c <= 0xFF3A or 0xFF41 <= c <= 0xFF5A:
        return True
    if 0x20000 <= c <= 0x2FA1F:
        return True
    return False


def _isDigitApprox(c: int) -> bool:
    return ord("0") <= c <= ord("9") or 0xFF10 <= c <= 0xFF19


def _isNlApprox(c: int) -> bool:
    return c == 10 or c == 13


def _isSpaceApprox(c: int) -> bool:
    if c in (0x20, 0x09, 0x0B, 0x0C, 0x0A, 0x0D, 0x85, 0xA0, 0x1680, 0x2028, 0x2029, 0x202F, 0x205F, 0x3000):
        return True
    return 0x2000 <= c <= 0x200A


def mirrorPieces(text: str):
    """Line-by-line port of the Fimbulvetr encodeSegment segmentation logic (equivalent branches of the same pretokenization regex)."""
    isLetter = _isLetterApprox
    isDigit = _isDigitApprox
    isNl = _isNlApprox
    isSpace = _isSpaceApprox
    cps = [ord(ch) for ch in text]
    n = len(cps)
    pieces = []
    i = 0

    def lowerAscii(c):
        return c + 32 if ord("A") <= c <= ord("Z") else c

    while i < n:
        if cps[i] == ord("'") and i + 1 < n:
            c1 = lowerAscii(cps[i + 1])
            ln = 0
            if c1 in (ord("s"), ord("t"), ord("m"), ord("d")):
                ln = 2
            elif c1 in (ord("r"), ord("v"), ord("l")) and i + 2 < n:
                c2 = lowerAscii(cps[i + 2])
                if (c1 == ord("r") and c2 == ord("e")) or (c1 == ord("v") and c2 == ord("e")) or (c1 == ord("l") and c2 == ord("l")):
                    ln = 3
            if ln:
                pieces.append(text[i:i + ln])
                i += ln
                continue
        if isLetter(cps[i]):
            j = i + 1
            while j < n and isLetter(cps[j]):
                j += 1
            pieces.append(text[i:j])
            i = j
            continue
        if (not isNl(cps[i])) and (not isDigit(cps[i])) and i + 1 < n and isLetter(cps[i + 1]):
            j = i + 2
            while j < n and isLetter(cps[j]):
                j += 1
            pieces.append(text[i:j])
            i = j
            continue
        if isDigit(cps[i]):
            pieces.append(text[i:i + 1])
            i += 1
            continue
        k = i + 1 if cps[i] == ord(" ") else i
        s0 = k
        while k < n and (not isSpace(cps[k])) and (not isLetter(cps[k])) and (not isDigit(cps[k])):
            k += 1
        if k > s0:
            while k < n and isNl(cps[k]):
                k += 1
            pieces.append(text[i:k])
            i = k
            continue
        if isSpace(cps[i]):
            w = i
            while w < n and isSpace(cps[w]):
                w += 1
            lastNl = -1
            for t in range(i, w):
                if isNl(cps[t]):
                    lastNl = t
            if lastNl != -1:
                pieces.append(text[i:lastNl + 1])
                i = lastNl + 1
                continue
            if w == n:
                pieces.append(text[i:w])
                i = w
                continue
            if w - i >= 2:
                pieces.append(text[i:w - 1])
                i = w - 1
                continue
            pieces.append(text[i:w])
            i = w
            continue
        pieces.append(text[i:i + 1])
        i += 1
    return pieces


def regexPieces(text: str):
    r"""Independent implementation of the same pretokenization regex (by Unicode category, not relying on re's \p{L} support), used for cross-checking."""
    import unicodedata

    def isL(c):
        return unicodedata.category(c).startswith("L")

    def isN(c):
        return unicodedata.category(c).startswith("N")

    def isS(c):
        return c.isspace()

    out = []
    i = 0
    n = len(text)
    while i < n:
        m = None
        low = text[i:i + 3].lower()
        for suf in ("'re", "'ve", "'ll", "'s", "'t", "'m", "'d"):
            if low.startswith(suf):
                m = text[i:i + len(suf)]
                break
        if m is None:
            if isL(text[i]):
                j = i
                while j < n and isL(text[j]):
                    j += 1
                m = text[i:j]
            elif text[i] not in "\r\n" and not isN(text[i]) and i + 1 < n and isL(text[i + 1]):
                j = i + 1
                while j < n and isL(text[j]):
                    j += 1
                m = text[i:j]
        if m is None and isN(text[i]):
            m = text[i]
        if m is None:
            j = i + 1 if text[i] == " " else i
            k = j
            while k < n and not isS(text[k]) and not isL(text[k]) and not isN(text[k]):
                k += 1
            if k > j:
                p = k
                while p < n and text[p] in "\r\n":
                    p += 1
                m = text[i:p]
        if m is None:
            j = i
            while j < n and isS(text[j]):
                j += 1
            q = j - 1
            while q >= i and text[q] not in "\r\n":
                q -= 1
            if q >= i:
                m = text[i:q + 1]
        if m is None:
            j = i
            while j < n and isS(text[j]):
                j += 1
            if j == n:
                m = text[i:j]
            elif j - i >= 2:
                m = text[i:j - 1]
        if m is None:
            j = i
            while j < n and isS(text[j]):
                j += 1
            if j > i:
                m = text[i:j]
        if m is None:
            m = text[i]
        out.append(m)
        i += len(m)
    return out


def createTokenizer():
    from tokenizers import Regex, Tokenizer, models, pre_tokenizers

    tok = Tokenizer(models.BPE())
    split = pre_tokenizers.Split(Regex(PRETOK_PATTERN), behavior="isolated")
    try:
        byteLevel = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)
    except TypeError:
        # older tokenizers versions lack the use_regex parameter
        byteLevel = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.pre_tokenizer = pre_tokenizers.Sequence([split, byteLevel])
    return tok


def trainTokenizer(docs, outPath, vocabSize=32000, length=None):
    """docs: iterable of texts; length: number of documents (only for progress display)."""
    from tokenizers import pre_tokenizers, trainers

    tok = createTokenizer()
    trainer = trainers.BpeTrainer(
        vocab_size=vocabSize,
        min_frequency=2,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=sorted(set(pre_tokenizers.ByteLevel.alphabet())),
    )
    tok.train_from_iterator(docs, trainer=trainer, length=length)
    outPath = Path(outPath)
    outPath.parent.mkdir(parents=True, exist_ok=True)
    tok.save(str(outPath))
    return tok


def loadTokenizer(path: str) -> "Tokenizer":
    from tokenizers import Tokenizer

    return Tokenizer.from_file(str(path))


def encodeIds(tok, text: str):
    """Encode to a list of token ids (no extra special tokens added, but control tokens in the text are recognized)."""
    return tok.encode(text, add_special_tokens=False).ids


def exportGgufMeta(tok):
    """Extract tokens/merges/token_type needed by GGUF from tokenizer.json."""
    tjson = json.loads(tok.to_str())
    added = {a["content"]: a for a in tjson.get("added_tokens", [])}
    vocab = tok.get_vocab()
    n = max(vocab.values()) + 1
    tokens = [None] * n
    for t, i in vocab.items():
        tokens[i] = t
    if any(t is None for t in tokens):
        raise RuntimeError("词表 id 不连续，无法导出")
    tokenTypes = [3 if (t in added) else 1 for t in tokens]
    merges = []
    for m in tjson["model"].get("merges", []):
        merges.append(m if isinstance(m, str) else m[0] + " " + m[1])
    return tokens, merges, tokenTypes
