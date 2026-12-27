"""Recording (raw audio + measurements + metadata) and playback backend.

A recording directory contains
  meta.json          configuration, backend description, calibration, events,
                     absolute index of the first sample, software version
  rx.f32 / tx.f32    interleaved float32 stereo raw streams (also .wav on close)
  measurements.npz   engine history for the recorded interval
  markers.json       experiment step markers (if any)

Raw audio is written incrementally from the DSP worker thread (never from
the audio callback).  Playback feeds the raw streams through an identical
receiver, so every analysis can be repeated offline with other settings.
"""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import numpy as np

from . import __version__
from .audio.base import AudioBackend


def _jsonable(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, complex):
        return [o.real, o.imag]
    if hasattr(o, "__dict__"):
        return o.__dict__
    return str(o)


class Recorder:
    def __init__(self, engine, directory, save_raw=True, note=""):
        self.engine = engine
        self.dir = Path(directory)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.save_raw = save_raw
        self.note = note
        self.first_index = None
        self.n = 0
        self.markers = []
        self._rx = open(self.dir / "rx.f32", "wb") if save_raw else None
        self._tx = open(self.dir / "tx.f32", "wb") if save_raw else None
        self.t_start = time.time()
        self.hist_start = engine.history.n
        self.statuses = []
        self.active = True
        engine.raw_consumers.append(self._consume)
        engine.log(f"recording to {self.dir}")

    def _consume(self, n0, rx, tx, status):
        if not self.active:
            return
        if self.first_index is None:
            self.first_index = int(n0)
        elif n0 != self.first_index + self.n:
            self.statuses.append((int(n0), "index discontinuity"))
        if self._rx is not None:
            self._rx.write(np.ascontiguousarray(rx, np.float32).tobytes())
            self._tx.write(np.ascontiguousarray(tx, np.float32).tobytes())
        if status:
            self.statuses.append((int(n0), status))
        self.n += len(rx)

    def mark(self, label, **info):
        t = self.engine.backend.n / self.engine.fs
        self.markers.append({"t": t, "label": label, **info})

    def stop(self):
        if not self.active:
            return self.dir
        self.active = False
        try:
            self.engine.raw_consumers.remove(self._consume)
        except ValueError:
            pass
        if self._rx is not None:
            self._rx.close()
            self._tx.close()
            for k in ("rx", "tx"):
                write_wav_from_f32(self.dir / f"{k}.f32", self.dir / f"{k}.wav", self.engine.fs)
        eng = self.engine
        n_new = eng.history.n - self.hist_start
        hist = eng.history.last(n_new) if n_new > 0 else {}
        np.savez_compressed(self.dir / "measurements.npz", **hist)
        meta = {
            "version": __version__, "created": self.t_start, "note": self.note,
            "fs": eng.fs, "first_index": self.first_index, "n_samples": self.n,
            "config": eng.cfg.to_dict(), "backend": eng.backend.describe(),
            "calibration": eng.cal.to_dict(), "events": eng.events,
            "statuses": self.statuses, "out_fs": eng.out_fs,
            "data_kind": "simulated" if eng.backend.name == "sim" else
                         ("playback" if eng.backend.name == "file" else "hardware"),
        }
        (self.dir / "meta.json").write_text(json.dumps(meta, indent=1, default=_jsonable))
        (self.dir / "markers.json").write_text(json.dumps(self.markers, indent=1, default=_jsonable))
        eng.log(f"recording saved: {self.dir} ({self.n / eng.fs:.1f} s)")
        return self.dir


def write_wav_from_f32(src, dst, fs):
    from scipy.io import wavfile
    src = Path(src)
    if src.stat().st_size == 0:
        return
    data = np.memmap(src, dtype=np.float32, mode="r").reshape(-1, 2)
    wavfile.write(dst, fs, np.asarray(data))


def load_recording(directory):
    d = Path(directory)
    meta = json.loads((d / "meta.json").read_text())
    out = {"meta": meta, "dir": d}
    if (d / "measurements.npz").exists():
        with np.load(d / "measurements.npz", allow_pickle=False) as z:
            out["hist"] = {k: z[k] for k in z.files}
    if (d / "markers.json").exists():
        out["markers"] = json.loads((d / "markers.json").read_text())
    for k in ("rx", "tx"):
        p = d / f"{k}.f32"
        if p.exists() and p.stat().st_size:
            out[k] = np.memmap(p, dtype=np.float32, mode="r").reshape(-1, 2)
    return out


class FileBackend(AudioBackend):
    """Replays a recording's raw rx/tx streams at their original indices."""
    name = "file"

    def __init__(self, directory, block=480, realtime=False):
        rec = load_recording(directory)
        meta = rec["meta"]
        super().__init__(meta["fs"], block)
        self.rx = rec["rx"]
        self.tx = rec["tx"]
        self.n = int(meta.get("first_index") or 0)
        self.first = self.n
        self.meta = meta
        self.markers = rec.get("markers", [])
        self.realtime = realtime
        self._thread = None
        self.finished = False

    def set_source(self, src):
        pass                                # playback ignores the source

    def step(self, n_blocks=1):
        for _ in range(n_blocks):
            i = self.n - self.first
            if i >= len(self.rx):
                self.finished = True
                self.running = False
                return False
            j = min(i + self.block, len(self.rx))
            status = ""
            for (n0, st) in self.meta.get("statuses", []):
                if self.n <= n0 < self.n + (j - i):
                    status = st
            self._deliver(self.n, np.asarray(self.rx[i:j]), np.asarray(self.tx[i:j]), status)
        return True

    def _run(self):
        period = self.block / self.fs
        t_next = time.perf_counter()
        while self.running and self.step(1):
            if self.realtime:
                t_next += period
                dt = t_next - time.perf_counter()
                if dt > 0:
                    time.sleep(dt)
            else:
                time.sleep(0)

    def start(self):
        self.running = True
        self._thread = threading.Thread(target=self._run, daemon=True, name="playback")
        self._thread.start()

    def stop(self):
        self.running = False
        if self._thread is not None:
            self._thread.join(timeout=2)

    def describe(self):
        d = super().describe()
        d["source_recording"] = self.meta.get("backend")
        d["source_kind"] = self.meta.get("data_kind")
        return d
