"""Creates backend + engine for the GUI and CLI (hardware, simulator, playback)."""
from __future__ import annotations

from ..config import AppConfig
from ..engine import Engine


class Session:
    def __init__(self, cfg: AppConfig, kind="sim", playback_dir=None, realtime=True):
        self.cfg = cfg
        self.kind = kind
        self.scenario = None
        if kind == "sim":
            from ..audio.sim import SimBackend, SimParams, controlled_scenario
            self.scenario = controlled_scenario()
            import copy
            params = SimParams(geometry=copy.deepcopy(cfg.geometry))   # true geometry of the sim
            self.backend = SimBackend(cfg.audio.fs, cfg.audio.block, params, self.scenario,
                                      realtime=realtime)
        elif kind == "file":
            from ..datalog import FileBackend, load_recording
            meta = load_recording(playback_dir)["meta"]
            self.cfg = AppConfig.from_dict(meta["config"])
            self.backend = FileBackend(playback_dir, cfg.audio.block, realtime=realtime)
        elif kind == "wasapi":
            from ..audio.wasapi import WasapiBackend
            self.backend = WasapiBackend(cfg.audio)
        else:
            raise ValueError(kind)
        self.engine = Engine(self.cfg, self.backend)

    def start(self):
        self.engine.start()

    def stop(self):
        self.engine.stop()
