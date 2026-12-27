"""Real hardware backend: full-duplex WASAPI stream via sounddevice."""
from __future__ import annotations

import numpy as np

from .base import AudioBackend


def list_devices():
    import sounddevice as sd
    apis = sd.query_hostapis()
    out = []
    for i, d in enumerate(sd.query_devices()):
        out.append({"index": i, "name": d["name"], "api": apis[d["hostapi"]]["name"],
                    "in": d["max_input_channels"], "out": d["max_output_channels"],
                    "fs": d["default_samplerate"]})
    return out


def _match(name, hints, exclude):
    n = name.lower()
    return any(h in n for h in hints) and not any(e in n for e in exclude)


def find_internal_devices(cfg):
    """Pick WASAPI internal mic array and speakers, excluding external devices.

    Explicit indices or name substrings in cfg override the heuristics.
    Raises with the full device list if nothing suitable is found.
    """
    devs = list_devices()
    wasapi = [d for d in devs if "wasapi" in d["api"].lower()]

    def resolve(sel, kind, hints):
        key = "in" if kind == "input" else "out"
        if isinstance(sel, int):
            return sel
        cands = [d for d in wasapi if d[key] >= 2]
        if isinstance(sel, str):
            cands = [d for d in cands if sel.lower() in d["name"].lower()]
        else:
            cands = [d for d in cands if _match(d["name"], hints, cfg.exclude_name_hints)]
        if not cands:
            listing = "\n".join(f"  [{d['index']}] {d['api']}: {d['name']} "
                                f"(in {d['in']}, out {d['out']})" for d in devs)
            raise RuntimeError(f"No internal stereo {kind} device found.\n{listing}\n"
                               "Set audio.input_device/output_device in phonos.json.")
        return cands[0]["index"]

    return (resolve(cfg.input_device, "input", cfg.input_name_hints),
            resolve(cfg.output_device, "output", cfg.output_name_hints))


class WasapiBackend(AudioBackend):
    name = "wasapi"

    def __init__(self, cfg):
        super().__init__(cfg.fs, cfg.block)
        self.cfg = cfg
        self.stream = None
        self.devices = find_internal_devices(cfg)
        self.status_count = 0

    def _callback(self, indata, outdata, frames, time, status):
        n0, tx = self._next_tx(frames)
        outdata[:] = tx
        st = ""
        if status:
            st = str(status)
            self.status_count += 1
            if status.input_overflow or status.output_underflow:
                self.xruns += 1
        self._deliver(n0, indata.copy(), tx, st)

    def start(self):
        import sounddevice as sd
        extra = None
        if self.cfg.wasapi_exclusive:
            extra = sd.WasapiSettings(exclusive=True)
        self.stream = sd.Stream(device=self.devices, samplerate=self.fs,
                                blocksize=self.block, channels=(2, 2),
                                dtype="float32", callback=self._callback,
                                latency=self.cfg.latency, extra_settings=extra)
        self.stream.start()
        self.running = True

    def stop(self):
        if self.stream is not None:
            self.stream.stop()
            self.stream.close()
            self.stream = None
        self.running = False

    def describe(self):
        import sounddevice as sd
        d = super().describe()
        d["input"] = sd.query_devices(self.devices[0])["name"]
        d["output"] = sd.query_devices(self.devices[1])["name"]
        if self.stream is not None:
            d["latency_s"] = list(self.stream.latency)
        d["exclusive"] = self.cfg.wasapi_exclusive
        return d
