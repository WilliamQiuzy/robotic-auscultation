"""Nominal optics shared by the photometric simulator and estimator."""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from demo.contact.depth import CALIBRATION, ORIGIN, PERIOD
from demo.contact.simulate import TARGET
from demo.contact.trial import REFERENCE

LIGHT = np.array([-0.24, 0.0, 0.48])
SWEEP = 0.005 * np.array([0, 6, -5, 3, -2, 5, -6, 1, -3, 4, -1, 2, -4])
RIM = 0.026
CAP = range(31, 39)
COLUMNS = np.arange(252, 305, 2) + 0.5
ROWS = np.arange(-18, 19)
CENTER = ORIGIN - TARGET
ROT = CALIBRATION.world_from_optical[:3, :3]


@dataclass(frozen=True)
class Packet:
    depth: np.ndarray
    joints: np.ndarray
    image: np.ndarray | None
    frame: int


@lru_cache(96)
def program(frame):
    # Fixed commands from the nominal path, never from actual simulated positions.
    if frame in CAP:
        x, z = REFERENCE[frame * PERIOD] - 0.045, -0.006 + 0.002 * (frame - CAP.start)
    else:
        x, z = 0.0, float(SWEEP[frame]) if frame < len(SWEEP) else RIM
    uv = CALIBRATION.project(TARGET + [x, 0.0, z])[0]
    angle = np.arctan((z - LIGHT[2]) / (x - LIGHT[0]))
    return float(angle), np.floor(uv[1]) + 0.5 + ROWS


def rays(uv):
    return np.column_stack((CALIBRATION.rays(uv), np.ones(len(uv)))) @ ROT.T
