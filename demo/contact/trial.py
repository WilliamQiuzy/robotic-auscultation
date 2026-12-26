"""Paired, headless contact trials. Controller inputs are limited to past observations."""

from dataclasses import dataclass
from functools import lru_cache

import mujoco as mj
import numpy as np

from .depth import DepthStream, Noise, Registration
from .simulate import (
    DURATION,
    GOAL_N,
    HOLD,
    HZ,
    SPRING,
    command,
    model_xml,
    run,
    trajectory,
)

MODES = ("position", "original", "spring", "frozen", "center", "rim")
REGIMES = ("standard", "delayed", "blackout", "shifted")
CLOCK = np.arange(DURATION * HZ) / HZ
REFERENCE = command(CLOCK)
FORCE_GOAL = SPRING * np.maximum(0.0, REFERENCE)
WINDOW = slice(2100, 8050)
DWELL = slice(*(int(t * HZ) for t in HOLD))


@dataclass(frozen=True)
class Case:
    seed: int
    regime: str
    surface: np.ndarray
    motion: np.ndarray
    noise: Noise


def make_case(seed, regime):
    rng = np.random.default_rng([seed, 0])
    y, z = np.meshgrid(*([np.linspace(-0.045, 0.045, 11)] * 2))
    tilt_y, tilt_z = rng.uniform(-0.075, 0.075, 2)
    curve_y, curve_z = rng.uniform(0.35, 2.1, 2)
    patch = tilt_y * y + tilt_z * z + curve_y * y * y + curve_z * z * z
    patch += rng.uniform(0.00005, 0.0004) * np.sin(124 * y + 58 * z)
    offset = rng.uniform(-0.006, 0.006)
    phase = 2 * np.pi * CLOCK / rng.uniform(2.8, 5.2) + rng.uniform(-np.pi, np.pi)
    amplitude = rng.uniform(0.001, 0.00375)
    wave = np.sin(phase)
    if regime == "shifted":
        wave = 0.8 * wave + 0.2 * np.sin(2 * phase + 0.45)
    noise = {
        "standard": Noise(0.7, 0.05, 40),
        "delayed": Noise(1.5, 0.20, 160),
        "blackout": Noise(0.7, 0.05, 40, blackout=(1350, 4500)),
        "shifted": Noise(1.5, 0.20, 120, bias_mm=float(rng.choice([-3, 3]))),
    }[regime]
    return Case(seed, regime, patch, offset + amplitude * wave, noise)


@lru_cache(maxsize=1)
def shared_ik():
    return trajectory(mj.MjModel.from_xml_string(model_xml()))


class Controller:
    """Bounded changes to the nominal axial command, measured in metres."""

    def __init__(self, mode, gain, handoff):
        if mode not in MODES[2:]:
            raise ValueError(mode)
        self.vision = None if mode == "spring" else Registration(mode)
        self.gain = gain
        self.handoff = handoff
        self.correction = 0.0
        self.visual = 0.0
        self.trace = np.zeros((len(CLOCK), 2))

    def step(self, tick, nominal, travel, depth):
        if self.vision and depth is not None:
            self.vision.update(depth)
        delta = 0.0
        if self.vision and tick < self.handoff:
            # Low-pass vision before adding it to the integral spring correction.
            target = min(0.011, max(-0.011, self.vision.estimate))
            delta = min(0.000014, max(-0.000014, 0.012 * (target - self.visual)))
            self.visual += delta
        if 2100 <= tick < 8050 and (nominal > 0 or travel > 0.00015):
            delta += self.gain * (max(0.0, nominal) - max(0.0, travel)) / HZ
        if tick >= 8050:
            delta = -0.006 * self.correction
        self.correction = min(0.0115, max(-0.0115, self.correction + min(0.00003, max(-0.00003, delta))))
        self.trace[tick] = self.visual, self.correction
        return min(0.020, max(-0.16, nominal + self.correction))


GAIN = 180
HANDOFF = 3050


def simulate(case, mode, gain=GAIN, handoff=HANDOFF, *, on_frame=None):
    if mode not in MODES:
        raise ValueError(mode)
    axial = np.empty(len(CLOCK))
    controller = Controller(mode, gain, handoff) if mode in MODES[2:] else None
    camera = DepthStream(case.seed, case.noise) if controller and controller.vision else None
    rows = run(
        feedback=mode == "original",
        surface=case.surface,
        ik=shared_ik(),
        motion=case.motion,
        controller=controller,
        camera=camera,
        axial=axial,
        on_frame=on_frame,
    )
    return rows, controller, camera, axial


def score(rows, axial):
    force = rows[:, 1]
    active = np.flatnonzero(force > 0.05)
    if not np.isfinite(rows).all() or not np.isfinite(axial).all():
        raise ValueError("Non-finite simulation state")
    return {
        "mae_n": float(np.mean(np.abs(force[WINDOW] - FORCE_GOAL[WINDOW]))),
        "hold_n": float(np.mean(np.abs(force[DWELL] - GOAL_N))),
        "peak_n": float(np.max(force)),
        "axial_n": float(np.mean(np.abs(axial[WINDOW] - FORCE_GOAL[WINDOW]))),
        "axial_hold_n": float(np.mean(np.abs(axial[DWELL] - GOAL_N))),
        "axial_peak_n": float(np.max(axial)),
        "peak_mm": float(np.max(rows[:, 2]) * 1000),
        "touch_ms": int(active[0]) - 2650 if active.size else None,
        "loss_ms": int(np.sum(force[DWELL] <= 0.05)),
    }
