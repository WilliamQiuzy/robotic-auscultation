"""Generate noisy stripe images. Simulator-only geometry stays in this module."""

from functools import lru_cache

import mujoco as mj
import numpy as np

from demo.contact.depth import ORIGIN
from demo.contact.probe_trials import DELAY
from demo.contact.simulate import TARGET
from demo.occlusion.trials import InstrumentedCamera

from .rig import CAP, COLUMNS, LIGHT, Packet, program, rays


@lru_cache(16)
def fan(frame):
    u, v = np.meshgrid(COLUMNS, program(frame)[1])
    directions = rays(np.stack((u, v), -1).reshape(-1, 2))
    return directions / np.linalg.norm(directions, axis=1)[:, None]


def blocked(points, start, position, rotation, radius):
    """Occlusion of the incoming light by each solid cylinder of the pad."""
    o = (start - position) @ rotation
    r = (points - start) @ rotation
    xy = r[:, :2]
    t = -(xy @ o[:2]) / np.maximum((xy**2).sum(axis=1), 1e-15)

    def cylinder(a, b, width):
        with np.errstate(divide="ignore", invalid="ignore"):
            lo = (a - o[2]) / r[:, 2]
            hi = (b - o[2]) / r[:, 2]
        near = np.maximum(0, np.minimum(lo, hi))
        far = np.minimum(0.999999, np.maximum(lo, hi))
        ray = np.clip(t, near, far)
        return (far >= near) & (
            ((o[:2] + ray[:, None] * xy) ** 2).sum(axis=1) <= width**2
        )

    return cylinder(-0.045, -0.003, radius) | cylinder(-0.0025, 0, 0.026)


class StripeCamera(InstrumentedCamera):
    def __init__(
        self,
        case,
        field,
        *,
        jitter=0.00035,
        loss=False,
        ramp=0.0,
        dark=False,
        window=(1000, 1800),
    ):
        super().__init__(case, field)
        self.seed = case.seed
        self.photo = np.random.default_rng([case.seed, 617])
        self.plane_error = self.photo.normal(0, jitter)
        self.emitter = LIGHT + self.photo.normal(0, [0.00006, 0, 0.00010])
        self.loss = loss
        self.dark = dark
        self.ramp = ramp
        self.window = window
        self.pad = self.data.body("pad")
        self.reflect = self.photo.uniform(0.55, 1.0, len(COLUMNS))

    def capture(self, model, data, tick):
        super().capture(model, data, tick)
        if tick + DELAY not in self.pending:
            return
        packet = self.pending[tick + DELAY]
        frame = tick // self.period
        if self.ramp:
            # Perturb the target only. Actual first-hit classes are internal.
            offset = self.ramp * np.clip(
                (tick - self.window[0]) / (self.window[1] - self.window[0]), 0, 1
            )
            packet.depth[self.hit == 0] += offset
        image = None
        if (
            (frame < 13 or frame >= CAP.start)
            and not self.dark
            and not (self.loss and frame >= CAP.stop)
        ):
            image = self.render(frame)
        self.pending[tick + DELAY] = Packet(packet.depth, packet.joints, image, frame)

    def render(self, frame):
        photo = np.random.default_rng([self.seed, 619, frame])
        vec = fan(frame if frame in CAP else min(13, frame))
        # Query every ray independently. Bulk raycasts can skip heightfield triangles.
        depth = np.fromiter(
            (
                mj.mj_ray(self.model, self.data, ORIGIN, v, None, True, -1, None)
                for v in vec
            ),
            float,
            len(vec),
        )
        p = ORIGIN + depth[:, None] * vec
        angle = program(frame)[0] + (self.plane_error + photo.normal(0, 0.00012)) / 1.2
        loc = p - TARGET - self.emitter
        miss = np.cos(angle) * loc[:, 2] - np.sin(angle) * loc[:, 0]
        use = (abs(miss) < 0.006) & (depth > 0)
        ix = np.flatnonzero(use)
        shade = blocked(
            p[ix],
            self.emitter + TARGET,
            self.pad.xpos,
            self.pad.xmat.reshape(3, 3),
            self.field.radius,
        )
        strength = np.zeros(len(vec))
        strength[ix] = np.exp(-0.5 * (miss[ix] / 0.00075) ** 2) * (~shade)
        # Ambient-subtracted intensity image in an 8-bit camera crop.
        strength = strength.reshape(-1, len(COLUMNS))
        a = photo.normal(12, 4.5, strength.shape) + 195 * strength * self.reflect[
            None, :
        ] * photo.normal(1, 0.08, strength.shape)
        a[:, photo.random(len(COLUMNS)) < 0.13] = 0
        a[photo.random(a.shape) < 0.001] = 230
        return np.clip(a, 0, 255).astype(np.uint8)
