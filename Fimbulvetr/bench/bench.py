# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Tsukikage-Studio / JingYiZhang
# Created: 2026-12-27
#
# Engine performance regression benchmark. Runs the CLI against a GGUF model
# and parses the CLI's own [load]/[gen] timing lines, so the benchmark
# measures the exact user-facing binary path (mmap load, prefill, decode).
# Machine-independent checks (AVX2 speedup, minimum throughput) run anywhere;
# --baseline adds an absolute comparison for the reference machine that
# produced bench/baseline.json.
"""Benchmark fimbulvetr decode/prefill throughput and detect regressions.

Examples:
  python bench.py --exe build/Release/fimbulvetr.exe --model bench-fixtures/tiny-q8_0.gguf \
      --baseline bench/baseline.json --out bench-result.json
  python bench.py ... --save-baseline bench/baseline.json
"""
import argparse
import json
import os
import platform
import re
import statistics
import subprocess
import sys
import time

RE_LOAD = re.compile(
    r"\[load\]\s+([0-9.]+)s\s+threads=(\d+)\s+simd=(\w+)\s+via=(\w+)")
RE_GEN = re.compile(
    r"\[gen\]\s+prompt=(\d+)\s+prefill=([0-9.]+)s\s+gen=(\d+)\s+decode=([0-9.]+)s\s+([0-9.]+)\s+tok/s"
    r"(?:\s+total=([0-9.]+)s)?")


def runOnce(exe, model, prompt, maxTokens, threads, scalar):
    env = os.environ.copy()
    if scalar:
        env["FIMBULVETR_NO_AVX2"] = "1"
    else:
        env.pop("FIMBULVETR_NO_AVX2", None)
    cmd = [exe, "-m", model, "--raw", "-p", prompt, "-n", str(maxTokens), "--temp", "0", "--seed", "42"]
    if threads:
        cmd += ["--threads", str(threads)]
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace",
                          env=env, timeout=600)
    wall = time.perf_counter() - t0
    if proc.returncode != 0:
        raise SystemExit("engine failed (exit %d): %s\n%s" % (
            proc.returncode, " ".join(cmd), (proc.stderr or proc.stdout)[-800:]))
    text = (proc.stdout or "") + "\n" + (proc.stderr or "")
    mLoad = RE_LOAD.search(text)
    mGen = RE_GEN.search(text)
    if not mGen:
        raise SystemExit("cannot parse [gen] line from engine output:\n%s" % text[-800:])
    promptTok = int(mGen.group(1))
    prefillSec = float(mGen.group(2))
    genTok = int(mGen.group(3))
    decodeSec = float(mGen.group(4))
    reportedTokS = float(mGen.group(5))
    decodeTokS = (genTok / decodeSec) if decodeSec > 0 else reportedTokS
    return {
        "loadSec": float(mLoad.group(1)) if mLoad else None,
        "threads": int(mLoad.group(2)) if mLoad else None,
        "simd": mLoad.group(3) if mLoad else None,
        "via": mLoad.group(4) if mLoad else None,
        "promptTokens": promptTok,
        "prefillSec": prefillSec,
        "prefillTokPerSec": (promptTok / prefillSec) if prefillSec > 0 else 0.0,
        "genTokens": genTok,
        "decodeSec": decodeSec,
        "decodeTokPerSec": decodeTokS,
        "wallSec": wall,
    }


def medianField(runs, key):
    vals = [r[key] for r in runs if r.get(key) is not None]
    if not vals:
        return None
    if key in ("threads", "promptTokens", "genTokens", "simd", "via"):
        return vals[0]
    return statistics.median(vals)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", default="build/Release/fimbulvetr.exe")
    ap.add_argument("--model", required=True)
    ap.add_argument("--prompt", default="The quick brown fox jumps over the lazy dog.")
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--runs", type=int, default=3, help="AVX2/primary runs; median is reported")
    ap.add_argument("--scalar-runs", type=int, default=3, help="scalar (FIMBULVETR_NO_AVX2=1) runs")
    ap.add_argument("--threads", type=int, default=4, help="fixed thread count keeps tiny-model timings stable; 0 = engine default")
    ap.add_argument("--min-decode-tok-s", type=float, default=0.0,
                    help="fail if median decode throughput is below this absolute floor")
    ap.add_argument("--min-avx2-speedup", type=float, default=0.0,
                    help="fail if AVX2 / scalar decode ratio is below this (skipped on scalar-only hosts)")
    ap.add_argument("--baseline", default="", help="baseline JSON from --save-baseline")
    ap.add_argument("--tolerance-pct", type=float, default=None,
                    help="allowed regression vs baseline (default: baseline's tolerancePct or 25)")
    ap.add_argument("--save-baseline", default="", help="write current metrics as a new baseline JSON")
    ap.add_argument("--out", default="", help="write full result JSON to this path")
    args = ap.parse_args()

    if not os.path.exists(args.exe):
        raise SystemExit("engine binary not found: %s" % args.exe)
    runs = []
    for _ in range(args.runs):
        r = runOnce(args.exe, args.model, args.prompt, args.max_tokens, args.threads, scalar=False)
        if r["genTokens"] <= 0:
            raise SystemExit("engine generated 0 tokens (model stopped immediately); check fixture")
        runs.append(r)
    simd = runs[0]["simd"]
    primary = {k: medianField(runs, k) for k in runs[0]}

    scalarRuns = []
    avx2Speedup = None
    if simd == "avx2" and args.scalar_runs > 0:
        for _ in range(args.scalar_runs):
            scalarRuns.append(runOnce(args.exe, args.model, args.prompt, args.max_tokens,
                                      args.threads, scalar=True))
        scalarMedian = {k: medianField(scalarRuns, k) for k in scalarRuns[0]}
        if scalarMedian["decodeTokPerSec"] and scalarMedian["decodeTokPerSec"] > 0:
            avx2Speedup = primary["decodeTokPerSec"] / scalarMedian["decodeTokPerSec"]
        primary["scalar"] = scalarMedian

    metrics = {
        "loadSec": primary["loadSec"],
        "prefillTokPerSec": primary["prefillTokPerSec"],
        "decodeTokPerSec": primary["decodeTokPerSec"],
        "avx2DecodeSpeedup": avx2Speedup,
    }
    print("[bench] model=%s simd=%s via=%s gen=%d prompt=%d" % (
        args.model, primary["simd"], primary["via"], primary["genTokens"], primary["promptTokens"]))
    print("[bench] load=%.3fs prefill=%.1f tok/s decode=%.1f tok/s (median of %d)" % (
        primary["loadSec"] or 0.0, metrics["prefillTokPerSec"], metrics["decodeTokPerSec"], len(runs)))
    if avx2Speedup is not None:
        print("[bench] avx2/scalar decode speedup=%.2fx" % avx2Speedup)

    failures = []
    if args.min_decode_tok_s > 0 and metrics["decodeTokPerSec"] < args.min_decode_tok_s:
        failures.append("decode %.1f tok/s below floor %.1f" % (
            metrics["decodeTokPerSec"], args.min_decode_tok_s))
    if args.min_avx2_speedup > 0:
        if avx2Speedup is None:
            print("[bench] avx2 speedup check skipped (host reports simd=%s)" % simd)
        elif avx2Speedup < args.min_avx2_speedup:
            failures.append("avx2 speedup %.2fx below %.2fx" % (avx2Speedup, args.min_avx2_speedup))

    if args.baseline:
        with open(args.baseline, "r", encoding="utf-8") as f:
            base = json.load(f)
        tol = args.tolerance_pct if args.tolerance_pct is not None else float(base.get("tolerancePct", 25.0))
        bm = base.get("metrics", {})
        for key, label in (("decodeTokPerSec", "decode"), ("prefillTokPerSec", "prefill")):
            if key in bm and bm[key] and metrics[key] is not None:
                floor = float(bm[key]) * (1.0 - tol / 100.0)
                print("[bench] baseline %s=%.1f current=%.1f floor=%.1f (-%.0f%%)" % (
                    label, float(bm[key]), metrics[key], floor, tol))
                if metrics[key] < floor:
                    failures.append("%s %.1f tok/s below baseline floor %.1f" % (
                        label, metrics[key], floor))

    result = {
        "schema": 1,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "model": args.model,
        "maxTokens": args.max_tokens,
        "prompt": args.prompt,
        "simd": simd,
        "metrics": metrics,
        "runs": runs,
        "scalarRuns": scalarRuns,
        "failures": failures,
        "passed": not failures,
    }
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)
    if args.save_baseline:
        base = {
            "schema": 1,
            "description": "Reference measurements on the maintainer machine (see result fields); "
                           "bench.py --baseline compares decode/prefill tok/s within tolerancePct.",
            "fixture": {
                "script": "FrostModel/makeTestGguf.py",
                "quant": "q8_0",
                "seed": 20261227,
                "maxTokens": args.max_tokens,
                "prompt": args.prompt,
            },
            "tolerancePct": 30.0,
            "reference": {
                "platform": platform.platform(),
                "processor": platform.processor(),
                "threads": primary["threads"],
            },
            "metrics": metrics,
        }
        os.makedirs(os.path.dirname(os.path.abspath(args.save_baseline)), exist_ok=True)
        with open(args.save_baseline, "w", encoding="utf-8") as f:
            json.dump(base, f, indent=2)
            f.write("\n")
        print("[bench] baseline written to %s" % args.save_baseline)

    if failures:
        print("[bench] FAIL: " + "; ".join(failures))
        return 1
    print("[bench] PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
