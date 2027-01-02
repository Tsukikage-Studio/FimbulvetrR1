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
from __future__ import annotations

import importlib.util
from typing import Callable, cast

import torch
from typing_extensions import override


def tritonUsable() -> bool:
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
    _orig_mod: torch.nn.Module
    _tag: str
    _compiled: Callable[..., object] | None
    _failed: bool

    def __init__(self, model: torch.nn.Module, tag: str) -> None:
        # PyTorch's Module.__init__ has untyped *args/**kwargs stubs.
        super().__init__()
        self._orig_mod = model
        self._tag = tag
        self._compiled = None
        self._failed = False

    @override
    def forward(self, *args: object, **kwargs: object) -> object:
        if self._failed:
            return cast(object, self._orig_mod(*args, **kwargs))
        compiled = self._compiled
        if compiled is None:
            try:
                # PyTorch's torch.compile overloads are partially untyped.
                compiled = torch.compile(self._orig_mod)
                # Store outside Module._modules so the same parameters are not
                # registered twice under _orig_mod and _compiled.
                object.__setattr__(self, "_compiled", compiled)
            except Exception as e:
                self._disable(e)
                return cast(object, self._orig_mod(*args, **kwargs))
        try:
            return compiled(*args, **kwargs)
        except Exception as e:
            self._disable(e)
            return cast(object, self._orig_mod(*args, **kwargs))

    def _disable(self, exc: BaseException) -> None:
        self._failed = True
        object.__setattr__(self, "_compiled", None)
        try:
            torch._dynamo.reset()  # pyright: ignore[reportPrivateUsage]
        except Exception:
            pass
        print("[%s] torch.compile failed, falling back to eager: %s" % (self._tag, exc), flush=True)


def compileModel(
    model: torch.nn.Module, device: torch.device, enabled: bool, tag: str
) -> torch.nn.Module:
    """Wrap model with torch.compile when Triton is usable, else stay eager."""
    if not enabled or device.type != "cuda":
        return model
    if not tritonUsable():
        print("[%s] triton unavailable, running eager (torch.compile skipped)" % tag, flush=True)
        return model
    print("[%s] torch.compile enabled" % tag, flush=True)
    return _FallbackCompiled(model, tag)
