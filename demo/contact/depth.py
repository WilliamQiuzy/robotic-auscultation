"""Sparse first-hit RobotCam observations and a causal axial position estimator."""

from dataclasses import dataclass

import mujoco as mj
import numpy as np

from .robotcam import RobotCam
from .simulate import HZ, TARGET

PERIOD = HZ // 25
# Project a nominal grid once. The estimator never follows the true moving site.
Y, Z = np.meshgrid(np.arange(-35, 36, 7), np.arange(-35, 36, 7))
GRID = np.stack([np.zeros(Y.size), Y.ravel(), Z.ravel()], axis=1) * 0.001
RADIUS = np.linalg.norm(GRID, axis=1)
CORE = RADIUS < 0.018
RIM = (RADIUS >= 0.030) & (RADIUS <= 0.040)
FOOTPRINT = RADIUS <= 0.026
CALIBRATION = RobotCam.for_study()
PIXELS = np.floor(CALIBRATION.project(GRID + TARGET)[0]).astype(int)
ORIGIN = CALIBRATION.world_from_optical[:3, 3].copy()
RAYS = (
    np.column_stack([CALIBRATION.rays(PIXELS + 0.5), np.ones(len(GRID))])
    @ CALIBRATION.world_from_optical[:3, :3].T
)
LENGTHS = np.linalg.norm(RAYS, axis=1)
UNIT_RAYS = (RAYS / LENGTHS[:, None]).flatten()


@dataclass(frozen=True)
class Noise:
    sigma_mm: float
    missing: float
    delay_ms: int
    bias_mm: float = 0.0
    blackout: tuple[int, int] = (0, 0)


class DepthStream:
    """Only measured optical Z leaves this simulated sensor. IDs are for scoring."""

    period = PERIOD

    def __init__(self, seed, noise):
        self.rng = np.random.default_rng([seed, 1])
        self.noise = noise
        self.dist = np.empty(len(GRID))
        self.hits = np.empty(len(GRID), dtype=np.int32)
        self.pending = {}
        self.blocked = []

    def capture(self, model, data, tick):
        mj.mj_multiRay(
            model, data, ORIGIN, UNIT_RAYS, None, True, -1, self.hits, self.dist, None, len(GRID), 1.0
        )
        self.blocked.append(bool(self.hits[len(GRID) // 2] > 0))
        n = self.noise
        z = self.dist / LENGTHS + 0.001 * (n.bias_mm + n.sigma_mm * self.rng.standard_normal(len(GRID)))
        z[(self.dist <= 0) | (self.rng.random(len(GRID)) < n.missing)] = np.nan
        if not n.blackout[0] <= tick < n.blackout[1]:
            self.pending[tick + n.delay_ms] = z

    def poll(self, tick):
        return self.pending.pop(tick, None)


class Registration:
    """Estimate first contact from an initial footprint, then track common shifts."""

    def __init__(self, mode):
        self.mode = mode
        self.reference = None
        self.initial = []
        self.anchor = 0.0
        self.estimate = 0.0
        self.accepted = 0

    def update(self, depth):
        # Reject missing samples and distant foreground. No segmentation input.
        x = ORIGIN[0] + depth * RAYS[:, 0] - TARGET[0]
        x[np.abs(x) > 0.022] = np.nan
        if self.reference is None:
            if np.isfinite(x[FOOTPRINT]).sum() < 20:
                return
            self.initial.append(x)
            if len(self.initial) < 9:
                return
            samples = np.array(self.initial)
            n = np.isfinite(samples).sum(0)
            self.reference = np.nansum(samples, axis=0) / np.maximum(n, 1)
            self.reference[n < 3] = np.nan
            patch = self.reference[FOOTPRINT]
            if np.isfinite(patch).sum() < 20:
                self.reference = None
                self.initial.clear()
                return
            # A disk meets the near side of a tilted surface before its center.
            self.anchor = float(np.nanpercentile(patch, 10))
            self.estimate = self.anchor
        if self.mode == "frozen":
            return
        indices = RIM if self.mode == "rim" else CORE
        shift = x[indices] - self.reference[indices]
        shift = shift[np.isfinite(shift)]
        if len(shift) < 8:
            return
        self.estimate = self.anchor + float(np.median(shift))
        self.accepted += 1
