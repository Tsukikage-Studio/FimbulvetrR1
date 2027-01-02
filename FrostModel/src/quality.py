# -*- coding: utf-8 -*-
"""Document cleaning and rule-based quality filtering (pipeline front end, called by prepareData.py).

Pipeline order (per document):
  cleanText(raw) -> (cleaned, badRatio)
  checkQuality(cleaned, badRatio, cfg) -> rejection reason or None
  docDigest(cleaned) -> 128-bit digest (exact dedup / val dispatch hash)

All thresholds live in QualityConfig and are overridable from the command line; a threshold <= 0 disables that rule.
"""
import hashlib
import re

from dataclasses import dataclass

# CJK Unified Ideographs (+ Extension A, Compatibility Ideographs): the
# "chinese-ness" measure for the corpus. Keep ranges in sync with the
# tokenizer's char classes used elsewhere in the project.
_CJK_CLASS = r"\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff"
_NON_CJK_RE = re.compile("[^" + _CJK_CLASS + "]")
# Valid characters for junk-ratio: CJK + ASCII printable + CJK punctuation
# (U+3000-303F) + full-width forms (U+FF00-FFEF). Anything else counts as
# junk: control chars, replacement chars, private-use, mojibake, emoji, ...
_JUNK_RE = re.compile("[^" + _CJK_CLASS + r"\u3000-\u303f\uff00-\uffef\x20-\x7e\n\r\t]")
# Control chars except \n \t (C0 + DEL); C1 area is covered by the junk regex.
_CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
# Zero-width / directional marks / line separators / BOM: invisible fluff.
_ZW_RE = re.compile(r"[\u200b-\u200f\u2028-\u202f\u2060-\u2064\ufeff]")


@dataclass
class QualityConfig:
    minChars: int = 50              # minimum cleaned length in characters
    maxBadRatio: float = 0.02       # replacement/control/zero-width ratio limit
    minCjkRatio: float = 0.02       # minimum CJK ratio (drops non-Chinese docs)
    maxJunkRatio: float = 0.40      # max ratio of chars outside valid set
    minUniqueLineRatio: float = 0.5  # unique-line ratio (when >= minLinesForLineCheck)
    minLinesForLineCheck: int = 4
    minUniqueNgramRatio: float = 0.3  # sampled n-gram uniqueness (repetition guard)
    ngramLen: int = 8
    ngramSamples: int = 64
    minCharsForNgramCheck: int = 200


class DocStats:
    """Per-source counters for scanned / rejected / deduplicated documents."""

    def __init__(self):
        self.scanned = 0
        self.accepted = 0
        self.rejected = {}
        self.exactDup = 0
        self.nearDup = 0
        self.truncated = 0
        self.valDocs = 0
        self.trainDocs = 0
        self.valOverflow = 0
        self.docTokensSum = 0

    def reject(self, reason):
        self.rejected[reason] = self.rejected.get(reason, 0) + 1

    def toDict(self):
        docs = self.valDocs + self.trainDocs
        return {
            "scanned": self.scanned,
            "accepted": self.accepted,
            "rejected": dict(self.rejected),
            "exactDup": self.exactDup,
            "nearDup": self.nearDup,
            "truncated": self.truncated,
            "valDocs": self.valDocs,
            "trainDocs": self.trainDocs,
            "valOverflow": self.valOverflow,
            "avgDocTokens": round(self.docTokensSum / docs, 1) if docs else 0.0,
        }


def cleanText(raw: str):
    """Normalize line endings, strip control / zero-width chars; returns
    (cleaned, badRatio) where badRatio is the removed-junk share of the raw
    document. badRatio feeds the maxBadRatio quality rule."""
    if not raw:
        return "", 0.0
    t = raw.replace("\r\n", "\n").replace("\r", "\n")
    t2 = _CTRL_RE.sub("", t)
    bad = len(t) - len(t2)
    t3 = _ZW_RE.sub("", t2)
    bad += len(t2) - len(t3)
    bad += t3.count("\ufffd")
    cleaned = t3.strip()
    rawLen = max(len(raw), 1)
    return cleaned, bad / rawLen


def _ngramUniqueRatio(text, n, maxSamples):
    total = len(text) - n + 1
    if total <= 0:
        return 1.0
    step = max(1, total // maxSamples)
    seen = set()
    cnt = 0
    for i in range(0, total, step):
        seen.add(text[i : i + n])
        cnt += 1
        if cnt >= maxSamples:
            break
    return len(seen) / max(cnt, 1)


def checkQuality(text: str, badRatio: float, cfg: QualityConfig):
    """Rule-based quality gate. Returns a rejection reason string or None."""
    n = len(text)
    if n == 0:
        return "empty"
    if cfg.minChars > 0 and n < cfg.minChars:
        return "too_short"
    if cfg.maxBadRatio > 0 and badRatio > cfg.maxBadRatio:
        return "bad_chars"
    if cfg.minCjkRatio > 0:
        cjk = len(_NON_CJK_RE.sub("", text))
        if cjk / n < cfg.minCjkRatio:
            return "low_cjk"
    if cfg.maxJunkRatio > 0:
        junk = n - len(_JUNK_RE.sub("", text))
        if junk / n > cfg.maxJunkRatio:
            return "junk_heavy"
    if cfg.minUniqueLineRatio > 0:
        lines = [ln.strip() for ln in text.split("\n") if ln.strip()]
        if len(lines) >= cfg.minLinesForLineCheck and len(set(lines)) / len(lines) < cfg.minUniqueLineRatio:
            return "repeated_lines"
    if cfg.minUniqueNgramRatio > 0 and n >= cfg.minCharsForNgramCheck:
        if _ngramUniqueRatio(text, cfg.ngramLen, cfg.ngramSamples) < cfg.minUniqueNgramRatio:
            return "repetitive"
    return None


def docDigest(text: str) -> bytes:
    """128-bit BLAKE2b digest over the cleaned document text. Used both for
    exact-duplicate detection and for the deterministic train/val split."""
    return hashlib.blake2b(text.encode("utf-8", "ignore"), digest_size=16).digest()


def valBucket(digest: bytes) -> int:
    """Deterministic 0..65535 bucket from a document digest (first 2 bytes)."""
    return int.from_bytes(digest[:2], "big")
