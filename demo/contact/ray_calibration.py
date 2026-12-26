"""Use the approaching probe to correct a surface depth captured on the same pixel.

The controller sees timestamped measurements and the nominal tool only. All
distances are in metres. The housing is rigidly attached to the spring slide.
"""

from dataclasses import dataclass

import mujoco as mj
import numpy as np

from .depth import FOOTPRINT, GRID, ORIGIN, RAYS, Registration
from .simulate import model_xml

N = len(GRID)
DESIGN = np.column_stack([np.ones(N), GRID[:, 1:] / 0.035])
METHODS = (
    "shared",
    "affine",
    "smooth",
    "fixed",
    "shuffled",
    "paired",
    "centered",
    "regularized",
    "lead",
)
RADIUS = 0.032
# Gaussian kernel regression is an additional spatially smooth comparator.
KERNEL = np.exp(-np.sum((GRID[:, None] - GRID[None, :]) ** 2, axis=2) / (2 * 0.014**2))


@dataclass(frozen=True)
class Observation:
    depth: np.ndarray
    joints: np.ndarray


def intersections(position, rotation):
    """Optical Z and dZ/dR for reliable cap and cylindrical side intersections.

    Project the housing analytically, without a target model, instance mask or
    simulator raycast. Omit grazing rays, seams and the thin front disk.
    """
    origin = (ORIGIN - position) @ rotation
    direction = RAYS @ rotation
    cap = (-0.045 - origin[2]) / direction[:, 2]
    radial = np.linalg.norm(origin[:2] + cap[:, None] * direction[:, :2], axis=1)
    planar = radial < RADIUS - 0.002
    a = np.sum(direction[:, :2] ** 2, axis=1)
    b = direction[:, :2] @ origin[:2]
    root = np.sqrt(np.maximum(0, b * b - a * (origin[:2] @ origin[:2] - RADIUS**2)))
    side = (-b - root) / np.maximum(a, 1e-12)
    h = origin[2] + direction[:, 2] * side
    curved = (root > 0.31 * RADIUS) & (h > -0.041) & (h < -0.007) & ~planar
    z = np.where(planar, cap, np.where(curved, side, np.nan))
    derivative = np.where(curved, -RADIUS / np.maximum(root, 1e-12), 0.0)
    return z, derivative


class Pairs:
    """Accumulate each pixel's two kinds of residual without storing the video."""

    def __init__(self):
        self.count = np.zeros((2, N), dtype=int)
        self.total = np.zeros((2, N))
        self.jacobian = np.zeros(N)
        self.radius_delta = 0.0
        self.crossings = 0
        self.matches = 0

    def observe(self, depth, predicted, derivative):
        residual = depth - predicted
        good = np.isfinite(residual) & (np.abs(residual) < 0.014)
        for i, use in enumerate((good & (derivative == 0), good & (derivative < 0))):
            self.count[i, use] += 1
            self.total[i, use] += residual[use]
        self.jacobian[good] += derivative[good]

    def fit(self, method):
        cap, side = self.count
        use = (cap + side) >= 3
        overlap = (cap >= 2) & (side >= 2)
        self.crossings = int(overlap.sum())
        self.matches = int((use & FOOTPRINT).sum())
        if self.matches < 6:
            return np.zeros(N)
        # On a crossing ray, subtracting the two residuals eliminates its
        # fixed depth offset. The flat cap has zero radius derivative.
        if self.crossings >= 4 and method != "fixed":
            delta = (
                self.total[1, overlap] - side[overlap] * self.total[0, overlap] / cap[overlap]
            ) / self.jacobian[overlap]
            self.radius_delta = float(np.clip(np.median(delta), -0.002, 0.002))
        bias = (self.total.sum(0) - self.radius_delta * self.jacobian) / np.maximum(cap + side, 1)
        common = np.median(bias[use])
        if method == "shared":
            return np.full(N, common)
        if method == "affine":
            coeff = np.linalg.lstsq(DESIGN[use], bias[use], rcond=None)[0]
            return DESIGN @ coeff
        if method == "smooth":
            return common + KERNEL[:, use] @ np.linalg.solve(
                KERNEL[use][:, use] + 0.1 * np.eye(use.sum()), bias[use] - common
            )
        correction = np.where(use, bias, common)
        if method == "centered":
            correction -= common
        if method == "regularized":
            # Suppress the unidentifiable common offset when cross-material
            # transfer is uncertain and shrink estimates within the noise floor.
            scatter = np.median(abs(bias[use] - common))
            if scatter < 0.5e-3:
                return np.full(N, common if abs(common) > 0.6e-3 else 0.0)
            correction -= 0.5 * common
        if method == "shuffled":
            # Remove the identity of the matched ray while preserving its
            # empirical correction distribution within the footprint.
            idx = np.flatnonzero(FOOTPRINT & use)
            correction[idx] = correction[idx[::-1]]
        return correction


class CalibratedRim:
    def __init__(self, method):
        if method not in METHODS:
            raise ValueError(method)
        self.method = method
        self.model = mj.MjModel.from_xml_string(model_xml())
        self.data = mj.MjData(self.model)
        self.pad = self.data.body("pad")
        self.surface = Registration("rim")
        self.pairs = Pairs()
        self.estimate = 0.0
        self.history = []

    def update(self, observation):
        self.surface.update(observation.depth)
        if self.surface.reference is None:
            return
        self.data.qpos[:] = observation.joints
        mj.mj_kinematics(self.model, self.data)
        predicted, j = intersections(self.pad.xpos, self.pad.xmat.reshape(3, 3))
        self.pairs.observe(observation.depth, predicted, j)
        bias = self.pairs.fit(self.method)
        # Revise the old footprint only. The rim's current-minus-reference
        # motion already rejects a time-invariant additive pixel error.
        reference = self.surface.reference - bias * RAYS[:, 0]
        corrected_anchor = np.nanpercentile(reference[FOOTPRINT], 10)
        motion = self.surface.estimate - self.surface.anchor
        self.estimate = float(corrected_anchor + motion)
        if self.method == "lead":
            self.history.append(motion)
            if len(self.history) >= 7:
                slope = np.arange(-3, 4) @ self.history[-7:] / 28
                self.estimate += float(np.clip(4 * slope, -0.0015, 0.0015))
