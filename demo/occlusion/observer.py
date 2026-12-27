"""Separate visible surface samples from the moving housing using joint state."""

from dataclasses import dataclass

import mujoco as mj
import numpy as np

from demo.contact.depth import FOOTPRINT, ORIGIN, PERIOD, RAYS
from demo.contact.ray_calibration import intersections
from demo.contact.simulate import HZ, TARGET, model_xml

DT = PERIOD / HZ
N = len(RAYS)
AXIS = RAYS[:, 0]
ZERO = ORIGIN[0] - TARGET[0]


def shadow(position, rotation):
    """Conservative finite cylinder. Every other positive ray is a surface candidate."""
    origin = (ORIGIN - position) @ rotation
    direction = RAYS @ rotation
    # Closest point to the cylinder axis on the axial slab of the housing.
    a = (-0.048 - origin[2]) / direction[:, 2]
    b = (0.002 - origin[2]) / direction[:, 2]
    lo = np.maximum(0, np.minimum(a, b))
    hi = np.maximum(a, b)
    v = direction[:, :2]
    t = -(v @ origin[:2]) / np.maximum(np.sum(v * v, axis=1), 1e-12)
    t = np.minimum(np.maximum(t, lo), hi)
    radius2 = np.sum((origin[:2] + v * t[:, None]) ** 2, axis=1)
    return (hi >= lo) & (radius2 <= 0.035**2)


class ToolTrack:
    """Fit a free intercept per pixel and one radius perturbation per housing."""

    def __init__(self):
        self.count = np.zeros((2, N), int)
        self.sum = np.zeros((2, N))
        self.slope = np.zeros(N)
        self.radius = 0.0
        self.crossings = 0
        self.bias = np.full(N, np.nan)

    def push(self, reading, predicted, derivative):
        residual = reading - predicted
        use = np.isfinite(residual) & (reading > 0)
        for i, mask in enumerate((use & (derivative == 0), use & (derivative < 0))):
            self.count[i, mask] += 1
            self.sum[i, mask] += residual[mask]
        self.slope[use] += derivative[use]
        cap, side = self.count
        both = (cap >= 2) & (side >= 2)
        self.crossings = int(both.sum())
        if self.crossings >= 4:
            shifts = (self.sum[1, both] - side[both] * self.sum[0, both] / cap[both]) / self.slope[both]
            self.radius = float(np.clip(np.median(shifts), -0.002, 0.002))
        count = cap + side
        self.bias = AXIS * (self.sum.sum(axis=0) - self.slope * self.radius) / np.maximum(count, 1)
        self.bias[count < 3] = np.nan
        return use


@dataclass(frozen=True)
class Record:
    initial: np.ndarray
    tool: np.ndarray
    shift: float
    contact: float
    exposure: float

    @property
    def surface_error(self):
        return self.initial + self.shift - self.contact

    @property
    def contrast(self):
        return self.surface_error - self.tool


class Observer:
    """Inputs are optical depth in metres and eight measured encoder positions."""

    def __init__(self, *, calibrating=False):
        self.calibrating = calibrating
        self.model = mj.MjModel.from_xml_string(model_xml())
        self.data = mj.MjData(self.model)
        self.pad = self.data.body("pad")
        self.first = []
        self.initial = None
        self.tracker = ToolTrack()
        self.series = []
        self.tool_seen = np.zeros(N, bool)
        self.visible = np.zeros(N, bool)
        self.record = None
        self.time = 0.0
        self.last_event = None

    def update(self, observation):
        self.data.qpos[:] = observation.joints
        mj.mj_kinematics(self.model, self.data)
        p = self.pad.xpos
        rot = self.pad.xmat.reshape(3, 3)
        z = observation.depth
        time = DT * len(self.series)
        self.time = time
        predicted, j = intersections(p, rot)
        self.tool_seen = self.tracker.push(z, predicted, j)
        valid = np.isfinite(z) & (z > 0) & ~shadow(p, rot)
        x = ZERO + z * AXIS
        self.visible = valid
        if self.initial is None:
            self.first.append(np.where(valid, x, np.nan))
            if len(self.first) < 9:
                self.series.append(np.nan)
                return
            count = np.isfinite(self.first).sum(axis=0)
            self.initial = np.nansum(self.first, axis=0) / np.maximum(count, 1)
            self.initial[count < 3] = np.nan
        delta = x - self.initial
        good = valid & np.isfinite(delta) & (abs(delta) < 0.012)
        shift = float(np.median(delta[good])) if good.sum() >= 8 else np.nan
        self.series.append(shift)
        # First sustained slide deflection in a calibration pass.
        if (
            self.calibrating
            and time >= 2.0
            and self.record is None
            and np.isfinite(shift)
            and observation.joints[-1] > 0.00025
        ):
            if self.last_event is not None:
                self.record = self.last_event
            else:
                self.last_event = Record(
                    self.initial.copy(), self.tracker.bias.copy(), shift, float(p[0] - TARGET[0]), time
                )
        else:
            self.last_event = None

    def motion(self, lead=0.16):
        v = np.asarray(self.series[-9:])
        times = np.arange(1 - len(v), 1) * DT
        ok = np.isfinite(v)
        if ok.sum() < 5:
            return 0.0
        t = times[ok]
        y = v[ok]
        slope = (t - t.mean()) @ y / np.sum((t - t.mean()) ** 2)
        return float(y.mean() + np.clip(slope, -0.009, 0.009) * (lead - t.mean()))

    def harmonic(self):
        """First visit comparator. Fit a sinusoid with a free, unobservable constant."""
        values = np.asarray(self.series)
        times = DT * np.arange(len(values))
        good = np.isfinite(values)
        if good.sum() < 21:
            return 0.0
        freq = 2 * np.pi / np.linspace(2.5, 6.0, 15)
        angles = freq[:, None] * times[good]
        models = np.stack((np.sin(angles), np.cos(angles), np.ones_like(angles)), axis=2)
        coef = np.linalg.pinv(models) @ values[good]
        mse = np.mean((models @ coef[:, :, None] - values[good, None]) ** 2, axis=(1, 2))
        amp = np.linalg.norm(coef[:, :2], axis=1)
        weights = np.exp(-0.5 * (mse - mse.min()) * good.sum() / 0.00045**2 - 0.5 * (amp / 0.0035) ** 2)
        horizon = (times[-1] + 0.16) * freq
        predictions = coef[:, 0] * np.sin(horizon) + coef[:, 1] * np.cos(horizon)
        return float(np.average(np.clip(predictions, -0.004, 0.004), weights=weights))


def corrected_patch(initial, tool, prior, mode):
    """All terms are axial metres. Preserve the correspondence of camera rays."""
    if mode == "stored":
        return initial - prior.surface_error
    if mode == "probe":
        return initial - tool
    if mode == "reversed":
        return initial - tool - prior.contrast[::-1]
    if mode in ("matched", "static"):
        return initial - tool - prior.contrast
    raise ValueError(mode)


class Guidance:
    """Freeze calibration well before expected touch. Only visible motion updates later."""

    START = 1.72
    FREEZE = 2.08
    # Empirical residual position adjustment selected on the original 80 cases.
    TRIM = 0.0004
    MODES = ("matched", "static", "reversed", "probe", "stored", "relative", "phase", "pose")

    def __init__(self, mode, prior=None):
        if mode not in self.MODES:
            raise ValueError(mode)
        self.mode = mode
        self.prior = prior
        self.obs = Observer()
        self.estimate = 0.0
        self.anchor = None
        self.freeze = None
        self.n = 0
        self.crossings = 0
        self.scatter = None
        self.used = 0

    def update(self, observation):
        self.obs.update(observation)
        s = self.obs
        if s.initial is None:
            return
        if self.mode == "relative":
            self.estimate = 0.5 * s.motion()
            return
        if self.mode == "phase":
            self.estimate = s.harmonic()
            return
        if s.time < self.START or (self.mode != "probe" and self.prior is None):
            return
        if self.mode == "pose":
            self.estimate = self.prior.contact + self.TRIM
            return
        if self.freeze is None:
            if s.time > self.FREEZE or (self.mode != "stored" and s.tracker.crossings < 4):
                self.estimate = 0.0
                self.anchor = None
                return
            patch = corrected_patch(s.initial, s.tracker.bias, self.prior, self.mode)
            values = patch[FOOTPRINT & np.isfinite(patch)]
            if len(values) < 8:
                self.estimate = 0.0
                self.anchor = None
                return
            low, median, high = np.percentile(values, [10, 50, 90])
            self.scatter = float(high - low)
            self.n = len(values)
            self.crossings = s.tracker.crossings
            self.anchor = float(median)
            if s.time >= self.FREEZE:
                self.freeze = s.time
        self.used += 1
        self.estimate = self.anchor + self.TRIM + (0.0 if self.mode == "static" else s.motion())
