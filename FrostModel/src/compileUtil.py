# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Tsukikage-Studio / JingYiZhang
# Created: 2026-12-28
#
# Shared torch.compile helper for train.py / sft.py / dpo.py. torch.compile
# does not fail at wrap time when Triton is missing (PyTorch on Windows ships
# no Triton): the error surfaces only on the first forward call, so a
# try/except around torch.compile alone cannot fall back to eager. Checking
# Triton up front and catching runtime failures keeps every script usable
# without --noCompile. The eager module stays reachable as _orig_mod so
# stateDict() and named_parameters() behave like a plain or compiled module.
import importlib.util

import torch


def tritonUsable():
    if importlib.util.find_spec("triton") is None:
        return False
    try:
        from torch.utils._triton import has_triton
        return bool(has_triton())
    except Exception:
        # Older torch without the helper: let torch.compile try and rely on
        # the runtime fallback in _FallbackCompiled.
        return True


class _FallbackCompiled(torch.nn.Module):
    def __init__(self, model, tag):
        super().__init__()
        self._orig_mod = model
        self._tag = tag
        self._compiled = None
        self._failed = False

    def forward(self, *args, **kwargs):
        if self._failed:
            return self._orig_mod(*args, **kwargs)
        if self._compiled is None:
            try:
                compiled = torch.compile(self._orig_mod)
                # Store outside Module._modules so the same parameters are not
                # registered twice under _orig_mod and _compiled.
                object.__setattr__(self, "_compiled", compiled)
            except Exception as e:
                self._disable(e)
                return self._orig_mod(*args, **kwargs)
        try:
            return self._compiled(*args, **kwargs)
        except Exception as e:
            self._disable(e)
            return self._orig_mod(*args, **kwargs)

    def _disable(self, exc):
        self._failed = True
        object.__setattr__(self, "_compiled", None)
        try:
            torch._dynamo.reset()
        except Exception:
            pass
        print("[%s] torch.compile failed, falling back to eager: %s" % (self._tag, exc), flush=True)


def compileModel(model, device, enabled, tag):
    """Wrap model with torch.compile when Triton is usable, else stay eager."""
    if not enabled or device.type != "cuda":
        return model
    if not tritonUsable():
        print("[%s] triton unavailable, running eager (torch.compile skipped)" % tag, flush=True)
        return model
    print("[%s] torch.compile enabled" % tag, flush=True)
    return _FallbackCompiled(model, tag)
