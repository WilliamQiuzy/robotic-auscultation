"""Generate controlled first returns separately from the estimator's kinematic model."""

import xml.etree.ElementTree as ET
from dataclasses import dataclass

import mujoco as mj
import numpy as np

from .damping import DampedController
from .depth import GRID, LENGTHS, ORIGIN, PERIOD, UNIT_RAYS
from .ray_calibration import METHODS, CalibratedRim, Observation
from .simulate import model_xml, run
from .trial import CLOCK, HANDOFF, make_case, score, shared_ik

GROUPS = ("clean", "uniform", "spatial", "joint", "transfer", "outage")
ARMS = ("spring", "released", *METHODS, "ideal")
READOUT = 2250
DELAY = 80


@dataclass(frozen=True)
class Condition:
    bias: np.ndarray
    radius: float
    difference: float
    outage: bool


def condition(group, seed):
    if group not in GROUPS:
        raise ValueError(group)
    rng = np.random.default_rng([seed, 2])
    radius = 0.032
    bias = np.zeros(len(GRID))
    difference = 0.0
    if group == "uniform":
        bias[:] = rng.choice([-1, 1]) * 0.003
    elif group not in ("clean", "uniform"):
        # Spatial field with random orientation, phase and fixed pixel offsets.
        theta = rng.uniform(0, 2 * np.pi)
        y, z = GRID[:, 1:].T / 0.035
        a = y * np.cos(theta) + z * np.sin(theta)
        b = z * np.cos(theta) - y * np.sin(theta)
        bias = 0.0025 * np.sin(rng.uniform(2, 5) * a + rng.uniform(-np.pi, np.pi))
        bias += 0.0015 * np.cos(rng.uniform(2, 5) * b + rng.uniform(-np.pi, np.pi))
        bias += rng.uniform(-0.002, 0.002) + rng.normal(0, 0.001, len(GRID))
    if group in ("joint", "transfer", "outage"):
        radius += rng.choice([-1, 1]) * rng.uniform(0.0006, 0.0012)
    if group == "transfer":
        difference = rng.choice([-1, 1]) * 0.003
    return Condition(bias, radius, difference, group == "outage")


def first_returns(model, data, hit, distance):
    """Query each pixel independently to avoid version-dependent batch misses."""
    for i, ray in enumerate(UNIT_RAYS.reshape(-1, 3)):
        distance[i] = mj.mj_ray(model, data, ORIGIN, ray, None, True, -1, hit[i : i + 1])


class Measurements:
    """Independent optical scene. Only delayed depth and encoders leave it."""

    period = PERIOD

    def __init__(self, case, field, arm):
        self.field = field
        self.arm = arm
        xml = ET.fromstring(model_xml(case.surface, camera_head=True))
        housing = xml.find(".//body[@name='pad']/geom[2]")
        housing.set("size", f"{field.radius} .021")
        self.model = mj.MjModel.from_xml_string(ET.tostring(xml, encoding="unicode"))
        self.data = mj.MjData(self.model)
        self.noise = np.random.default_rng([case.seed, 3])
        self.encoders = np.random.default_rng([case.seed, 4])
        self.pending = {}
        self.dist = np.empty(len(GRID))
        self.hit = np.empty(len(GRID), dtype=np.int32)

    def capture(self, model, data, tick):
        if tick + DELAY >= HANDOFF or (self.field.outage and tick >= 1200):
            return
        d = self.data
        d.mocap_pos[:] = data.mocap_pos
        d.qpos[:] = data.qpos
        mj.mj_forward(self.model, d)
        first_returns(self.model, d, self.hit, self.dist)
        z = self.dist / LENGTHS + self.noise.normal(0, 0.00085, len(GRID))
        if self.arm != "ideal":
            z += self.field.bias + self.field.difference * (self.hit > 0)
        z[(self.dist <= 0) | (self.noise.random(len(GRID)) < 0.1)] = np.nan
        q = d.qpos.copy()
        q[:7] += self.encoders.normal(0, 0.0001, 7)
        q[7] += self.encoders.normal(0, 0.00005)
        self.pending[tick + DELAY] = Observation(z, q) if self.arm in METHODS else z

    def poll(self, tick):
        return self.pending.pop(tick, None)


class TrialController(DampedController):
    def __init__(self, arm):
        if arm not in ARMS:
            raise ValueError(arm)
        super().__init__("spring" if arm == "spring" else "rim", 18)
        if arm in METHODS:
            self.vision = CalibratedRim(arm)
        self.readout = {}

    def step(self, tick, nominal, travel, depth):
        result = super().step(tick, nominal, travel, depth)
        if tick == READOUT and isinstance(self.vision, CalibratedRim):
            p = self.vision.pairs
            self.readout = {
                "radius_mm": 1000 * p.radius_delta,
                "crossings": p.crossings,
                "matches": p.matches,
            }
        return result


def simulate(group, seed, arm, *, on_frame=None):
    case = make_case(seed, "standard")
    field = condition(group, seed)
    controller = TrialController(arm)
    stream = Measurements(case, field, arm) if controller.vision else None
    axial = np.empty(len(CLOCK))
    rows = run(
        feedback=False,
        surface=case.surface,
        ik=shared_ik(),
        motion=case.motion,
        controller=controller,
        camera=stream,
        axial=axial,
        on_frame=on_frame,
    )
    stats = score(rows, axial)
    if stats["touch_ms"] is None:
        stats["touch_ms"] = 7350
    stats.update(controller.readout, group=group, seed=seed, arm=arm)
    if controller.readout:
        stats["radius_error_mm"] = abs(stats["radius_mm"] - 1000 * (field.radius - 0.032))
    # Scoring only. The discrete near quantile approximates the first-contact
    # offset over the nominal disk and does not enter the control loop.
    y, z = np.meshgrid(*([np.linspace(-0.045, 0.045, 11)] * 2))
    truth = np.percentile(case.surface[np.hypot(y, z) <= 0.026], 10) + case.motion[READOUT]
    stats["offset_error_mm"] = abs(float(controller.trace[READOUT, 0] - truth)) * 1000
    return stats, rows, controller
