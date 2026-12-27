"""Fixed-capacity, thread-safe ring buffers for time series records."""
from __future__ import annotations

import threading

import numpy as np


class History:
    def __init__(self, capacity=30000):
        self.cap = int(capacity)
        self.arrays = {}
        self.n = 0
        self.lock = threading.Lock()

    def append(self, rec: dict):
        with self.lock:
            i = self.n % self.cap
            for k, v in rec.items():
                v = np.asarray(v)
                a = self.arrays.get(k)
                if a is None or a.shape[1:] != v.shape:
                    dt = complex if np.iscomplexobj(v) else (bool if v.dtype == bool else float)
                    a = np.full((self.cap,) + v.shape, np.nan if dt is not bool else False, dt)
                    self.arrays[k] = a
                a[i] = v
            self.n += 1

    def __len__(self):
        return min(self.n, self.cap)

    def last(self, count=None, keys=None):
        with self.lock:
            m = len(self)
            if count is None or count > m:
                count = m
            if count == 0:
                return {}
            end = self.n % self.cap
            idx = (np.arange(end - count, end)) % self.cap
            ks = keys if keys is not None else list(self.arrays)
            return {k: self.arrays[k][idx].copy() for k in ks if k in self.arrays}

    def all(self):
        return self.last(None)

    def clear(self):
        with self.lock:
            self.arrays = {}
            self.n = 0
