"""Weak Python owners of native handles borrowed from a PolyCtx."""
from threading import Lock
from weakref import WeakSet


class ContextOwners:
    def __init__(self):
        self._by_ctx = {}
        self._lock = Lock()

    def add(self, ctx, owner):
        with self._lock:
            owners = self._by_ctx.get(ctx)
            if owners is None:
                owners = self._by_ctx[ctx] = WeakSet()
        # The caller serializes access to this specific context.
        owners.add(owner)

    def dispose(self, ctx, release):
        with self._lock:
            owners = self._by_ctx.get(ctx)
        if owners is None:
            return
        for owner in list(owners):
            # A reset JIT can subsequently capture under a different context.
            if owner._ctx == ctx:
                release(owner)
        # Keep the registry available for retry if any release raised.
        with self._lock:
            del self._by_ctx[ctx]
