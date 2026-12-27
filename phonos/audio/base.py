"""Audio backend abstraction.

A backend owns the clock.  For every block it
  1. asks the current Source for `frames` output samples at absolute index n0,
  2. delivers (n0, rx, tx, status) to a consumer via `on_block`.

`on_block` is called from the audio thread and must be O(1) and non-blocking:
the standard consumer just appends to a deque (see engine.BlockQueue).
All DSP happens in a separate worker thread.
"""
from __future__ import annotations

import threading

import numpy as np

from ..signals import Silence, Source


class AudioBackend:
    name = "base"

    def __init__(self, fs=48000, block=480):
        self.fs = int(fs)
        self.block = int(block)
        self._source: Source = Silence(fs)
        self._pending: Source | None = None
        self.n = 0                      # absolute index of next block
        self.on_block = None
        self.running = False
        self.xruns = 0
        self._lock = threading.Lock()

    # -- source switching happens at a block boundary in the audio thread --
    def set_source(self, src: Source):
        self._pending = src

    @property
    def source(self):
        return self._pending or self._source

    def _next_tx(self, frames):
        if self._pending is not None:
            self._source, self._pending = self._pending, None
        n0 = self.n
        tx = self._source.render(n0, frames)
        return n0, tx

    def _deliver(self, n0, rx, tx, status=""):
        self.n = n0 + len(rx)
        cb = self.on_block
        if cb is not None:
            cb(n0, rx, tx, status)

    def start(self):
        raise NotImplementedError

    def stop(self):
        self.running = False

    def describe(self) -> dict:
        return {"backend": self.name, "fs": self.fs, "block": self.block}
