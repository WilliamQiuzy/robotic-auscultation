"""First-visit shape estimate followed by two independent motion observations."""

import numpy as np

from demo.contact.depth import ORIGIN, PERIOD, RAYS
from demo.contact.simulate import HZ
from demo.occlusion.observer import AXIS, Observer

from .geometry import design, fit, points, reference_angle
from .rig import CAP, CENTER, SWEEP

THETA = 2 * np.pi * np.arange(72) / 72
DISK = design(
    np.vstack(
        [
            r * np.column_stack([np.cos(THETA), np.sin(THETA)])
            for r in [0, 0.009, 0.017, 0.026]
        ]
    )
)
DT = PERIOD / HZ


def predict(series, lead=0.214):
    x = np.asarray(series[-10:])
    ok = np.isfinite(x)
    if ok.sum() < 5 or not ok[-3:].any():
        return None
    t = (np.arange(len(x)) + 1 - len(x))[ok] * DT
    y = x[ok]
    d = t - t.mean()
    rate = np.clip(d @ y / (d @ d), -0.009, 0.009)
    return float(y.mean() + rate * (lead - t.mean()))


def profile(samples):
    if sum(len(group) >= 6 for group in samples) < 9:
        return None
    # Center time powers on the epoch of the nine-frame ToF reference.
    t = (np.arange(len(samples)) - 4) / 6
    basis = np.column_stack((t, t * t - (t[:9] ** 2).mean()))
    offsets = np.repeat(basis, [len(v) for v in samples], axis=0)
    return fit(np.concatenate(samples), offsets)


def visible(xyz, obs):
    """Reject points concealed by the housing using measured encoders."""
    if not len(xyz):
        return xyz
    rotation = obs.pad.xmat.reshape(3, 3)
    o = (ORIGIN - obs.pad.xpos) @ rotation
    r = (xyz - CENTER) @ rotation
    a, b = (-0.048 - o[2]) / r[:, 2], (0.002 - o[2]) / r[:, 2]
    near = np.maximum(0, np.minimum(a, b))
    far = np.minimum(1.0, np.maximum(a, b))
    xy = r[:, :2]
    t = np.clip(-(xy @ o[:2]) / np.maximum(np.sum(xy * xy, axis=1), 1e-12), near, far)
    return xyz[
        (near > far) | (np.sum((o[:2] + t[:, None] * xy) ** 2, axis=1) > 0.035**2)
    ]


def drift_rate_projection(coeff):
    # Convert optical-axis differences to motion approximately normal to the patch.
    slopes = coeff[1:3] / 0.03
    return AXIS - RAYS[:, 1:] @ slopes


class FirstVisit:
    TRIM = 0.00045
    START = 1.8

    def __init__(self, mode="live"):
        if mode not in ("live", "tof", "rim", "static", "nominal"):
            raise ValueError(mode)
        self.mode = mode
        self.obs = Observer()
        self.scan = []
        self.angles = []
        self.angle = 0.0
        self.coeff = None
        self.anchor = None
        self.estimate = 0.0
        self.offset = None
        self.raw = []
        self.optical = []
        self.motion = []
        self.innovation = []
        self.bias = 0.0
        self.rim_count = 0
        self.points = 0
        self.first = None
        self.shifts = []
        self.missing = 0
        self.changed = False

    def update(self, packet):
        obs = self.obs
        if packet.frame != len(obs.series):
            raise ValueError(
                "Expected regular delayed packets, including missing measurements"
            )
        obs.update(packet)
        i = packet.frame
        if i < len(SWEEP):
            self.scan.append(packet.image)
            return
        if i in CAP and self.mode != "nominal":
            angle = reference_angle(i, packet.image, obs)
            if angle is not None:
                self.angles.append(angle)
        if i == CAP.stop - 1:
            if self.mode != "nominal" and len(self.angles) < 4:
                return
            if len(self.angles) >= 4:
                self.angle = float(np.median(self.angles))
            samples = [points(j, v, self.angle) for j, v in enumerate(self.scan)]
            self.points = sum(map(len, samples))
            self.coeff = profile(samples)
            if self.coeff is not None:
                self.anchor = float(np.min(DISK @ self.coeff))
                self.projection = drift_rate_projection(self.coeff)
                self.offset = self.surface_offset()
        if self.anchor is None or i < CAP.stop:
            return
        p = (
            visible(points(i, packet.image, self.angle), obs)
            if self.mode in ("live", "rim", "nominal")
            else np.empty((0, 3))
        )
        optical = np.nan
        if len(p) >= 4:
            delta = p[:, 0] - design(p[:, 1:]) @ self.coeff
            med = float(np.median(delta))
            if abs(med) < 0.011 and np.median(abs(delta - med)) < 0.0006:
                optical = med
                self.rim_count += 1
        apparent = self.tof_motion(packet)
        self.raw.append(apparent)
        self.optical.append(optical)
        estimate = self.fuse(apparent, optical)
        self.motion.append(estimate)
        self.shifts.append(self.bias)
        if obs.time < self.START:
            return
        movement = 0.0 if self.mode == "static" else predict(self.motion)
        if movement is None:
            self.missing += 1
            if self.missing >= 5:
                self.estimate = 0.0
        else:
            self.missing = 0
            self.estimate = self.anchor + self.TRIM + movement
            if self.first is None:
                self.first = i

    def surface_offset(self):
        # Initial ToF minus fitted surface intersection on each camera ray.
        x = np.full(len(AXIS), self.coeff[0])
        for _ in range(4):
            yz = CENTER[1:] + RAYS[:, 1:] * ((x - CENTER[0]) / AXIS)[:, None]
            x = design(yz) @ self.coeff
        self.reference = x
        return self.obs.initial - x

    def tof_motion(self, packet):
        x = self.reference
        z = packet.depth
        delta = (CENTER[0] + AXIS * z - self.offset - x) * (self.projection / AXIS)
        use = self.obs.visible & np.isfinite(delta) & (abs(delta) < 0.018)
        return float(np.median(delta[use])) if use.sum() >= 8 else np.nan

    def fuse(self, apparent, optical):
        if self.mode == "tof":
            return apparent
        if self.mode == "rim":
            return optical
        if np.isfinite(apparent) and np.isfinite(optical):
            gap = apparent - optical
            self.innovation.append(gap)
            if len(self.innovation) >= 3:
                new = float(np.median(self.innovation[-3:]))
                if self.changed or abs(new - self.bias) > 0.00070:
                    self.bias = new
                    self.changed = True
            if abs(gap - self.bias) > 0.00065 or self.changed:
                return optical
            return 0.60 * (apparent - self.bias) + 0.40 * optical
        if np.isfinite(optical):
            return optical
        return apparent - self.bias
