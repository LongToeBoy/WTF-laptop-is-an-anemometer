import copy
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from phonos.config import AppConfig  # noqa: E402
from phonos.engine import Engine  # noqa: E402
from phonos.audio.sim import SimBackend, SimParams, controlled_scenario  # noqa: E402


class SimRig:
    """Offline (non-real-time) simulator + engine, stepped deterministically."""

    def __init__(self, cfg=None, params=None):
        self.cfg = cfg or AppConfig()
        self.sc = controlled_scenario()
        self.be = SimBackend(self.cfg.audio.fs, self.cfg.audio.block,
                             params or SimParams(geometry=copy.deepcopy(self.cfg.geometry)),
                             self.sc, realtime=False)
        self.eng = Engine(self.cfg, self.be, autostart_worker=False)
        self.be.set_source(self.eng.source)

    def run(self, seconds):
        n = int(round(seconds * self.be.fs / self.be.block))
        for _ in range(0, n, 10):
            self.be.step(10)
            self.eng.process_pending(100000)

    def calibrate(self, warm=3.0, cal=5.0):
        self.run(warm)
        self.eng.request_calibration(cal)
        self.run(cal + 1.0)
        assert self.eng.cal.done

    def last(self, seconds):
        return self.eng.history.last(int(seconds * self.eng.out_fs))


@pytest.fixture
def rig():
    return SimRig()


@pytest.fixture
def calibrated_rig():
    r = SimRig()
    r.calibrate()
    return r
