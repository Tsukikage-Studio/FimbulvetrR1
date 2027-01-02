# -*- coding: utf-8 -*-
"""OpenAI-compatible HTTP server over the Fimbulvetr C ABI (ctypes, stdlib only).

Glue layer of the P5 concurrency roadmap stage 3: one engine process serves N
concurrent sessions through fvBatchStep (a single weight pass per layer for
the whole active batch), exposing the familiar endpoints:

  POST /v1/chat/completions   (ChatML template, stream + non-stream)
  POST /v1/completions        (raw prompt, stream + non-stream)
  GET  /v1/models, GET /health

Design notes:
- A single scheduler thread owns the engine (it is not thread-safe). Each
  loop iteration admits queued jobs into free slots, advances every
  still-prefilling job by ONE chunk (continuous batching: long prompts are
  sliced so they no longer stall the decode loop), then runs fvBatchStep for
  all decoding sessions and samples the next token per session. Finished
  jobs call fvReleaseSession, so slot memory scales with ACTIVE sessions.
- ctypes releases the GIL while inside C calls, so the HTTP handler threads
  never block the decode loop (they only wait on their own queue).
- numpy is used for sampling when available (a 64k-vocab softmax per token per
  session is hot in pure Python); a scalar fallback keeps the server usable
  without numpy.

Usage:
  python server.py --dll build/Release/fimbulvetr.dll \
      --model bench-fixtures/tiny-q8_0.gguf --sessions 8 --port 8080
"""
import argparse
import ctypes
import json
import queue
import random
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

try:
    import numpy as np
except ImportError:
    np = None


# ---------------------------------------------------------------------------
# ctypes bindings for fimbulvetr.h
# ---------------------------------------------------------------------------

class FvModelInfo(ctypes.Structure):
    _fields_ = [(name, ctypes.c_int) for name in (
        "structSize", "arch", "vocabSize", "layerCount", "embeddingLength",
        "headCount", "headCountKv", "headDim", "feedForwardLength",
        "expertCount", "expertUsedCount", "contextLength", "tieWordEmbeddings",
        "kvFp16", "kvWindow", "weightsMapped", "kvQ4")]


class Fv:
    """Raw ctypes bindings; keep this the only place that touches the DLL."""

    def __init__(self, dll_path: str):
        lib = ctypes.CDLL(dll_path)
        c = ctypes
        lib.fvCreate.argtypes = [c.c_char_p, c.c_int, c.c_int, c.c_char_p, c.c_int]
        lib.fvCreate.restype = c.c_void_p
        lib.fvDestroy.argtypes = [c.c_void_p]
        lib.fvReset.argtypes = [c.c_void_p]
        lib.fvVocabSize.argtypes = [c.c_void_p]
        lib.fvVocabSize.restype = c.c_int
        lib.fvThreadCount.restype = c.c_int
        lib.fvModelInfo.argtypes = [c.c_void_p, c.POINTER(FvModelInfo)]
        lib.fvModelInfo.restype = c.c_int
        lib.fvEncode.argtypes = [c.c_void_p, c.c_char_p, c.c_int, c.POINTER(c.c_int), c.c_int]
        lib.fvEncode.restype = c.c_int
        lib.fvDecode.argtypes = [c.c_void_p, c.POINTER(c.c_int), c.c_int, c.c_int, c.c_char_p, c.c_int]
        lib.fvDecode.restype = c.c_int
        lib.fvTokenId.argtypes = [c.c_void_p, c.c_char_p]
        lib.fvTokenId.restype = c.c_int
        lib.fvForward.argtypes = [c.c_void_p, c.c_int, c.c_int]
        lib.fvForward.restype = c.c_void_p
        lib.fvPrefill.argtypes = [c.c_void_p, c.POINTER(c.c_int), c.c_int, c.c_int]
        lib.fvPrefill.restype = c.c_void_p
        lib.fvPast.argtypes = [c.c_void_p]
        lib.fvPast.restype = c.c_int
        lib.fvLogits.argtypes = [c.c_void_p]
        lib.fvLogits.restype = c.c_void_p
        lib.fvSetPrefix.argtypes = [c.c_void_p, c.POINTER(c.c_int), c.c_int]
        lib.fvSetPrefix.restype = c.c_int
        lib.fvSetSessions.argtypes = [c.c_void_p, c.c_int]
        lib.fvSetSessions.restype = c.c_int
        lib.fvSelectSession.argtypes = [c.c_void_p, c.c_int]
        lib.fvSelectSession.restype = c.c_int
        lib.fvSessionPast.argtypes = [c.c_void_p, c.c_int]
        lib.fvSessionPast.restype = c.c_int
        lib.fvReleaseSession.argtypes = [c.c_void_p, c.c_int]
        lib.fvReleaseSession.restype = c.c_int
        lib.fvBatchStep.argtypes = [c.c_void_p, c.POINTER(c.c_int), c.POINTER(c.c_int),
                                    c.POINTER(c.c_int), c.c_int, c.POINTER(c.c_float),
                                    c.POINTER(c.c_int)]
        lib.fvBatchStep.restype = c.c_int
        self.lib = lib

    def create(self, model: str, threads: int, max_ctx: int):
        err = ctypes.create_string_buffer(512)
        h = self.lib.fvCreate(model.encode("utf-8"), threads, max_ctx, err, len(err))
        if not h:
            raise RuntimeError(err.value.decode("utf-8", "replace"))
        return h

    def logits_copy(self, handle, vocab: int):
        """Snapshot the engine's last logits into an owned numpy row."""
        ptr = self.lib.fvLogits(handle)
        if not ptr:
            raise RuntimeError("fvLogits returned NULL")
        buf = (ctypes.c_float * vocab).from_address(ptr)
        return np.frombuffer(buf, dtype=np.float32).copy() if np else list(buf)


# ---------------------------------------------------------------------------
# Engine wrapper: session bookkeeping on top of the raw ABI
# ---------------------------------------------------------------------------

class Engine:
    def __init__(self, dll: str, model: str, threads: int, sessions: int, max_ctx: int = 0):
        self.fv = Fv(dll)
        self.handle = self.fv.create(model, threads, max_ctx)
        h = self.handle
        self.vocab = self.fv.lib.fvVocabSize(h)
        info = FvModelInfo()
        info.structSize = ctypes.sizeof(FvModelInfo)
        if self.fv.lib.fvModelInfo(h, ctypes.byref(info)) != 0:
            raise RuntimeError("fvModelInfo failed")
        self.n_ctx = info.contextLength
        self.eot_id = self.token_id("<|endoftext|>")
        self.im_end_id = self.token_id("<|im_end|>")
        got = self.fv.lib.fvSetSessions(h, sessions)
        if got != sessions:
            raise RuntimeError("fvSetSessions(%d) returned %d" % (sessions, got))
        self.sessions = sessions
        self.model = model

    def close(self):
        if self.handle:
            self.fv.lib.fvDestroy(ctypes.c_void_p(self.handle))
            self.handle = None

    def token_id(self, token: str) -> int:
        return self.fv.lib.fvTokenId(self.handle, token.encode("utf-8"))

    def encode(self, text: str) -> list:
        n = self.fv.lib.fvEncode(self.handle, text.encode("utf-8"), 1, None, 0)
        if n <= 0:
            raise RuntimeError("fvEncode size query failed (%d)" % n)
        buf = (ctypes.c_int * n)()
        got = self.fv.lib.fvEncode(self.handle, text.encode("utf-8"), 1, buf, n)
        if got != n:
            raise RuntimeError("fvEncode count mismatch (%d != %d)" % (got, n))
        return list(buf)

    def decode(self, ids: list) -> str:
        if not ids:
            return ""
        arr = (ctypes.c_int * len(ids))(*ids)
        n = self.fv.lib.fvDecode(self.handle, arr, len(ids), 1, None, 0)
        if n <= 0:
            return ""
        out = ctypes.create_string_buffer(n + 1)
        got = self.fv.lib.fvDecode(self.handle, arr, len(ids), 1, out, n + 1)
        if got < 0:
            return ""
        return out.value.decode("utf-8", "replace")

    def select(self, idx: int):
        if self.fv.lib.fvSelectSession(self.handle, idx) != 0:
            raise RuntimeError("fvSelectSession(%d) failed" % idx)

    def reset(self):
        self.fv.lib.fvReset(self.handle)

    def clear_prefix(self):
        self.fv.lib.fvSetPrefix(self.handle, None, 0)

    def prefill(self, idx: int, ids: list):
        """Prefill one session's whole prompt in a single call; returns
        (last-token logits copy, past)."""
        return self.prefill_chunk(idx, ids, 0, len(ids), True)

    def prefill_chunk(self, idx: int, ids: list, start: int, end: int, want_logits: bool):
        """Feed ids[start:end] into session idx's KV cache (chunked prefill).
        start == 0 resets the session first. Intermediate chunks skip the
        logits copy; the final chunk returns (last-token logits, past)."""
        self.select(idx)
        if start == 0:
            self.clear_prefix()
            self.reset()
        chunk = ids[start:end]
        arr = (ctypes.c_int * len(chunk))(*chunk)
        ptr = self.fv.lib.fvPrefill(self.handle, arr, len(chunk), start)
        if not ptr:
            raise RuntimeError("fvPrefill failed for session %d" % idx)
        if want_logits:
            return self.fv.logits_copy(self.handle, self.vocab), self.fv.lib.fvPast(self.handle)
        return None, self.fv.lib.fvPast(self.handle)

    def release(self, idx: int):
        """Free a session's KV storage (fvReleaseSession): the slot stays
        valid and lazily reallocates on its next use."""
        if self.fv.lib.fvReleaseSession(self.handle, idx) != 0:
            raise RuntimeError("fvReleaseSession(%d) failed" % idx)

    def batch_step(self, idxs: list, toks: list, poss: list):
        """One batched decode step; returns logits rows [n][vocab] (copies)."""
        n = len(idxs)
        arrI = (ctypes.c_int * n)(*idxs)
        arrT = (ctypes.c_int * n)(*toks)
        arrP = (ctypes.c_int * n)(*poss)
        out = (ctypes.c_float * (n * self.vocab))()
        argm = (ctypes.c_int * n)()
        if self.fv.lib.fvBatchStep(self.handle, arrI, arrT, arrP, n, out, argm) != 0:
            raise RuntimeError("fvBatchStep failed")
        if np:
            flat = np.frombuffer(out, dtype=np.float32)
            return flat.reshape(n, self.vocab).copy()
        return [list(out[(i * self.vocab):((i + 1) * self.vocab)]) for i in range(n)]


# ---------------------------------------------------------------------------
# Sampling (greedy + temperature/top-k/top-p), numpy when available
# ---------------------------------------------------------------------------

def sample_token(logits, temp: float, top_k: int, top_p: float, rng: random.Random) -> int:
    if np:
        lg = logits.astype(np.float32)
        if temp <= 0.0:
            return int(lg.argmax())
        lg = lg / max(temp, 1e-5)
        lg -= lg.max()
        probs = np.exp(lg)
        probs /= probs.sum()
        if top_k > 0 and top_k < probs.size:
            keep = np.argpartition(probs, -top_k)[-top_k:]
            mask = np.zeros_like(probs, dtype=bool)
            mask[keep] = True
            probs = np.where(mask, probs, 0.0)
            probs /= probs.sum()
        if 0.0 < top_p < 1.0:
            order = np.argsort(-probs)
            sortedP = probs[order]
            cum = np.cumsum(sortedP)
            cut = int(np.searchsorted(cum, top_p)) + 1
            keep = order[:cut]
            mask = np.zeros_like(probs, dtype=bool)
            mask[keep] = True
            probs = np.where(mask, probs, 0.0)
            probs /= probs.sum()
        # Inverse-CDF draw with the job's own random.Random (np.random.choice
        # would bypass per-request seeding).
        cum = np.cumsum(probs)
        r = rng.random() * float(cum[-1])
        return int(min(np.searchsorted(cum, r), probs.size - 1))
    # scalar fallback
    n = len(logits)
    if temp <= 0.0:
        best = 0
        for i in range(1, n):
            if logits[i] > logits[best]:
                best = i
        return best
    scaled = sorted(range(n), key=lambda i: logits[i] / temp, reverse=True)
    if top_k > 0:
        scaled = scaled[:top_k]
    exps = {}
    m = max(logits[i] for i in scaled) / max(temp, 1e-5)
    total = 0.0
    for i in scaled:
        exps[i] = pow(2.718281828, logits[i] / temp - m)
        total += exps[i]
    cand = sorted(exps.items(), key=lambda kv: -kv[1])
    if 0.0 < top_p < 1.0:
        acc, cut = 0.0, len(cand)
        for j, (_, w) in enumerate(cand):
            acc += w / total
            if acc >= top_p:
                cut = j + 1
                break
        cand = cand[:cut]
        total = sum(w for _, w in cand)
    r = rng.random() * total
    acc = 0.0
    for i, w in cand:
        acc += w
        if acc >= r:
            return i
    return cand[-1][0] if cand else 0


# ---------------------------------------------------------------------------
# Scheduler: one thread owns the engine; HTTP threads only queue/wait
# ---------------------------------------------------------------------------

class Job:
    __slots__ = ("ids", "pos", "tok", "gen", "max_new", "temp", "top_k",
                 "top_p", "stop_ids", "rng", "out_q", "finish", "pf_pos")

    def __init__(self, ids, max_new, temp, top_k, top_p, stop_ids, seed):
        self.ids = ids
        self.pos = 0        # cache position of the NEXT token to feed
        self.tok = -1       # last sampled token; fed at self.pos on next step
        self.gen = 0        # generated tokens so far
        self.max_new = max_new
        self.temp = temp
        self.top_k = top_k
        self.top_p = top_p
        self.stop_ids = stop_ids
        self.rng = random.Random(seed)
        self.out_q = queue.Queue()
        self.finish = None  # "stop" | "length" | error message string
        self.pf_pos = 0     # prompt tokens already pushed into the cache


class Scheduler(threading.Thread):
    """Owns the engine exclusively (stage 3 continuous batching). Each loop
    pass: admit queued jobs into free slots, advance every prefilling job by
    ONE chunk (long prompts interleave with decode instead of stalling it),
    then fvBatchStep all decoding sessions together. Finished jobs are
    released (fvReleaseSession) so slot memory follows active sessions; the
    per-job output queues carry ("tok", id) tuples and a final None sentinel."""

    def __init__(self, engine: Engine, prefill_chunk: int = 128, log=print):
        super().__init__(daemon=True, name="fv-scheduler")
        self.engine = engine
        self.log = log
        self.chunk = max(1, prefill_chunk)
        self.pending = queue.Queue()
        self.active = {}     # slot -> Job (decoding)
        self.prefilling = {} # slot -> Job (prompt still being pushed)
        self.lock = threading.Lock()
        self.stats = {"requests": 0, "batch_steps": 0, "tokens": 0, "prefill_chunks": 0}

    def submit(self, job: Job) -> int:
        with self.lock:
            self.stats["requests"] += 1
            jid = self.stats["requests"]
        self.pending.put((jid, job))
        return jid

    def _free_slots(self):
        used = set(self.active) | set(self.prefilling)
        return [s for s in range(self.engine.sessions) if s not in used]

    def _finish_job(self, slot: int, job: Job, reason: str):
        job.finish = reason
        job.out_q.put(None)
        try:
            self.engine.release(slot)
        except Exception as e:
            self.log("[scheduler] release(slot %d) failed: %r" % (slot, e))

    def run(self):
        while True:
            try:
                self._admit()
                self._advance_prefill()
                if self.active:
                    self._step_active()
                elif not self.prefilling:
                    # Idle: poll instead of blocking on the queue — a blocking get
                    # here would consume a just-submitted job and drop it (the
                    # tuple is taken out before _admit ever sees it).
                    time.sleep(0.02)
            except Exception as e:  # never let the thread die holding jobs
                self.log("[scheduler] error: %r" % (e,))
                for jobs in (self.active, self.prefilling):
                    for job in jobs.values():
                        job.finish = "internal error: %s" % (e,)
                        job.out_q.put(None)
                self.active.clear()
                self.prefilling.clear()
                time.sleep(0.05)

    def _admit(self):
        for slot in self._free_slots():
            try:
                _, job = self.pending.get_nowait()
            except queue.Empty:
                return
            if len(job.ids) + job.max_new > self.engine.n_ctx:
                job.finish = "prompt + max_tokens exceed context"
                job.out_q.put(None)
                continue
            # First chunk: whole short prompts finish right here; long ones
            # park in self.prefilling and advance one chunk per loop pass.
            end = min(len(job.ids), self.chunk)
            if end >= len(job.ids):
                logits, past = self.engine.prefill_chunk(slot, job.ids, 0, end, True)
                self._promote(slot, job, logits, past)
            else:
                self.engine.prefill_chunk(slot, job.ids, 0, end, False)
                job.pf_pos = end
                self.stats["prefill_chunks"] += 1
                self.prefilling[slot] = job

    def _promote(self, slot: int, job: Job, logits, past):
        """A prompt finished prefilling: sample the first token from the last
        prompt logits, deliver it and either finish or start decoding."""
        job.pos = past
        job.tok = sample_token(logits, job.temp, job.top_k, job.top_p, job.rng)
        job.gen = 1
        self.stats["tokens"] += 1
        job.out_q.put(("tok", job.tok))
        if job.tok in job.stop_ids:
            self._finish_job(slot, job, "stop")
        elif job.gen >= job.max_new:
            self._finish_job(slot, job, "length")
        else:
            self.active[slot] = job

    def _advance_prefill(self):
        # One chunk per prefilling job per pass: decode steps keep running
        # between chunks, so a 4k-token prompt cannot head-of-line-block a
        # 4-token one. Chunked and whole-prompt prefill produce identical
        # caches (fvPrefill writes rows at absolute positions).
        for slot, job in list(self.prefilling.items()):
            end = min(len(job.ids), job.pf_pos + self.chunk)
            last = end >= len(job.ids)
            logits, past = self.engine.prefill_chunk(slot, job.ids, job.pf_pos, end, last)
            self.stats["prefill_chunks"] += 1
            self.prefilling.pop(slot)
            if last:
                self._promote(slot, job, logits, past)
            else:
                job.pf_pos = end
                self.prefilling[slot] = job

    def _step_active(self):
        slots = sorted(self.active)
        idxs = slots
        toks = [self.active[s].tok for s in slots]
        poss = [self.active[s].pos for s in slots]
        logits = self.engine.batch_step(idxs, toks, poss)
        self.stats["batch_steps"] += 1
        for row, s in zip(logits, slots):
            job = self.active[s]
            nxt = sample_token(row, job.temp, job.top_k, job.top_p, job.rng)
            job.pos += 1
            job.gen += 1
            self.stats["tokens"] += 1
            job.tok = nxt
            job.out_q.put(("tok", nxt))
            if nxt in job.stop_ids:
                self.active.pop(s)
                self._finish_job(s, job, "stop")
            elif job.gen >= job.max_new:
                self.active.pop(s)
                self._finish_job(s, job, "length")


# ---------------------------------------------------------------------------
# OpenAI-compatible HTTP layer (stdlib ThreadingHTTPServer + chunked SSE)
# ---------------------------------------------------------------------------

def chatml_prompt(messages) -> str:
    """Assemble the ChatML template the models are SFT'd on (same shape as the
    CLI's template handling)."""
    parts = []
    for m in messages:
        role = str(m.get("role", "user"))
        content = str(m.get("content", ""))
        parts.append("<|im_start|>%s\n%s<|im_end|>\n" % (role, content))
    parts.append("<|im_start|>assistant\n")
    return "".join(parts)


class ServerState:
    def __init__(self, engine: Engine, scheduler: Scheduler, model_id: str, log_requests: bool = False):
        self.engine = engine
        self.scheduler = scheduler
        self.model_id = model_id
        self.started = int(time.time())
        self.log_requests = log_requests


STATE = None  # set in main()


def _collect(job: Job, engine: Engine):
    """Drain a finished job: returns (text, token_ids, finish_reason)."""
    ids = []
    while True:
        item = job.out_q.get()
        if item is None:
            break
        ids.append(item[1])
    pieces = [engine.decode([i]) for i in ids]
    return "".join(pieces), ids, job.finish


def _stream_response(handler, job: Job, engine: Engine, resp_id: str, created: int, obj: str):
    """SSE stream: one chunk per token, final chunk with finish_reason, [DONE]."""
    handler.send_response(200)
    handler.send_header("Content-Type", "text/event-stream; charset=utf-8")
    handler.send_header("Cache-Control", "no-cache")
    handler.send_header("Transfer-Encoding", "chunked")
    handler.end_headers()

    def chunk(payload: bytes):
        handler.wfile.write(("%X\r\n" % len(payload)).encode() + payload + b"\r\n")
        handler.wfile.flush()

    finish = None
    while True:
        item = job.out_q.get()
        if item is None:
            finish = job.finish or "stop"
            break
        text = engine.decode([item[1]])
        if not text:
            continue
        data = {"id": resp_id, "object": obj, "created": created, "model": STATE.model_id,
                "choices": [{"index": 0, "delta": {"content": text}, "finish_reason": None}]}
        chunk(("data: " + json.dumps(data, ensure_ascii=False) + "\n\n").encode("utf-8"))
    tail = {"id": resp_id, "object": obj, "created": created, "model": STATE.model_id,
            "choices": [{"index": 0, "delta": {}, "finish_reason": finish}]}
    chunk(("data: " + json.dumps(tail, ensure_ascii=False) + "\n\n").encode("utf-8"))
    chunk(b"data: [DONE]\n\n")
    handler.wfile.write(b"0\r\n\r\n")
    handler.wfile.flush()


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):  # quieter default logging
        if STATE and STATE.log_requests:
            super().log_message(fmt, *args)

    def _json(self, code: int, payload: dict):
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/health":
            self._json(200, {"status": "ok", "active": len(STATE.scheduler.active),
                             "sessions": STATE.engine.sessions,
                             "stats": STATE.scheduler.stats})
        elif self.path == "/v1/models":
            self._json(200, {"object": "list", "data": [
                {"id": STATE.model_id, "object": "model", "created": STATE.started,
                 "owned_by": "fimbulvetr"}]})
        else:
            self._json(404, {"error": "not found"})

    def do_POST(self):
        if self.path not in ("/v1/chat/completions", "/v1/completions"):
            self._json(404, {"error": "not found"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8") or "{}")
        except (ValueError, json.JSONDecodeError):
            self._json(400, {"error": "invalid JSON body"})
            return

        chat = self.path.endswith("/chat/completions")
        if chat:
            messages = body.get("messages")
            if not isinstance(messages, list) or not messages:
                self._json(400, {"error": "messages must be a non-empty list"})
                return
            prompt_text = chatml_prompt(messages)
            stop_ids = {STATE.engine.im_end_id, STATE.engine.eot_id}
        else:
            prompt = body.get("prompt")
            if isinstance(prompt, list):
                prompt = "".join(str(p) for p in prompt)
            if not prompt:
                self._json(400, {"error": "prompt is required"})
                return
            prompt_text = str(prompt)
            stop_ids = {STATE.engine.eot_id}

        engine = STATE.engine
        ids = engine.encode(prompt_text)
        max_new = int(body.get("max_tokens", 128))
        if max_new <= 0 or len(ids) + max_new > engine.n_ctx:
            self._json(400, {"error": "max_tokens must be > 0 and prompt + max_tokens <= context (%d)"
                                      % engine.n_ctx})
            return
        stop_extra = body.get("stop")
        if isinstance(stop_extra, str):
            stop_extra = [stop_extra]
        for s in (stop_extra or []):
            sid = engine.token_id(str(s))
            if sid >= 0:
                stop_ids.add(sid)

        job = Job(ids=ids, max_new=max_new, temp=float(body.get("temperature", 1.0)),
                  top_k=int(body.get("top_k", 0)), top_p=float(body.get("top_p", 1.0)),
                  stop_ids=stop_ids, seed=body.get("seed") if body.get("seed") is not None
                  else random.randrange(1 << 30))
        jid = STATE.scheduler.submit(job)
        resp_id = "fv-%d-%d" % (jid, int(time.time()))
        created = int(time.time())
        obj = "chat.completion.chunk" if body.get("stream") else "chat.completion"
        try:
            if body.get("stream"):
                _stream_response(self, job, engine, resp_id, created, obj)
            else:
                text, gen_ids, finish = _collect(job, engine)
                if finish and finish.startswith("error:"):
                    self._json(400, {"error": finish})
                    return
                usage = {"prompt_tokens": len(ids), "completion_tokens": len(gen_ids),
                         "total_tokens": len(ids) + len(gen_ids)}
                if chat:
                    choice = {"index": 0, "message": {"role": "assistant", "content": text},
                              "finish_reason": finish or "stop"}
                else:
                    choice = {"index": 0, "text": text, "finish_reason": finish or "stop"}
                self._json(200, {"id": resp_id, "object": obj, "created": created,
                                 "model": STATE.model_id, "choices": [choice], "usage": usage})
        except (BrokenPipeError, ConnectionResetError):
            pass


def main():
    ap = argparse.ArgumentParser(description="Fimbulvetr OpenAI-compatible server")
    ap.add_argument("--dll", default="build/Release/fimbulvetr.dll", help="path to the shared ABI library")
    ap.add_argument("--model", required=True, help="GGUF model path")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--sessions", type=int, default=8, help="concurrent session slots")
    ap.add_argument("--prefill-chunk", type=int, default=128,
                    help="prompt tokens pushed per scheduler pass (chunked prefill)")
    ap.add_argument("--threads", type=int, default=0, help="engine threads (0 = auto)")
    ap.add_argument("--max-ctx", type=int, default=0, help="override context length (0 = GGUF value)")
    args = ap.parse_args()

    global STATE
    engine = Engine(args.dll, args.model, args.threads, args.sessions, args.max_ctx)
    print("[server] model=%s vocab=%d ctx=%d sessions=%d prefill_chunk=%d threads=%d"
          % (args.model, engine.vocab, engine.n_ctx, engine.sessions, args.prefill_chunk,
             args.threads or 0))
    sched = Scheduler(engine, prefill_chunk=args.prefill_chunk, log=print)
    sched.start()
    STATE = ServerState(engine, sched, model_id=args.model.replace("\\", "/").split("/")[-1])
    httpd = ThreadingHTTPServer((args.host, args.port), Handler)
    print("[server] listening on http://%s:%d (POST /v1/chat/completions, /v1/completions)"
          % (args.host, args.port))
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
        engine.close()


if __name__ == "__main__":
    main()

