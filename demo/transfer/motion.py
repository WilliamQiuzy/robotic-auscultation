"""Relative-only feedback for an untrusted absolute range reference."""

import numpy as np

from demo.contact.depth import FOOTPRINT, RAYS, RIM
from demo.contact.ray_calibration import CalibratedRim


class RelativeRim:
    """Use delayed within-pixel differences. The first nine exposures must be clear."""

    def __init__(self, gain=0.5):
        self.gain = gain
        self.estimate = 0.0
        self.reference = None
        self.start = []

    def update(self, depth):
        x = depth[RIM] * RAYS[RIM, 0]
        if self.reference is None:
            self.start.append(x)
            if len(self.start) < 9:
                return
            count = np.isfinite(self.start).sum(axis=0)
            self.reference = np.nansum(self.start, axis=0) / np.maximum(1, count)
            self.reference[count < 3] = np.nan
        delta = x - self.reference
        valid = np.isfinite(delta) & (np.abs(delta) < 0.010)
        if valid.sum() >= 8:
            self.estimate = float(self.gain * np.median(delta[valid]))


class GuardedRim:
    """Keep a motion estimate separate from the absolute range estimator."""

    def __init__(self):
        self.motion = RelativeRim()
        self.absolute = CalibratedRim("paired")
        self.estimate = 0.0
        self.trusted = False
        self.used = 0

    def update(self, observation):
        self.motion.update(observation.depth)
        self.absolute.update(observation)
        self.estimate = self.motion.estimate
        self.trusted = False
        ref = self.absolute.surface.reference
        pairs = self.absolute.pairs
        if ref is None or pairs.matches < 6 or pairs.crossings < 4:
            return
        corrected = ref - pairs.fit("paired") * RAYS[:, 0]
        if plausible_anchor(corrected) is not None:
            self.trusted = True
            self.used += 1
            self.estimate = self.absolute.estimate


def plausible_anchor(reference):
    """Check the visible support and spread of one candidate contact patch."""
    known = reference[FOOTPRINT]
    known = known[np.isfinite(known)]
    if len(known) < 32:
        return None
    near, far = np.percentile(known, [10, 90])
    if far - near > 0.005 or abs(near) > 0.009:
        return None
    return float(near)


class SplitRim(GuardedRim):
    """Require plausible anchors at both ends of an unknown common transfer fraction."""

    def update(self, observation):
        super().update(observation)
        if not self.trusted:
            return
        surface, pairs = self.absolute.surface, self.absolute.pairs
        # Keep the spatial differences, but remove the uniform component.
        bias = pairs.fit("centered")
        other = plausible_anchor(surface.reference - bias * RAYS[:, 0])
        if other is None:
            self.trusted = False
            self.used -= 1
            self.estimate = self.motion.estimate
            return
        relative = surface.estimate - surface.anchor
        self.estimate = 0.5 * (self.absolute.estimate + other + relative)


class SupportedRim(CalibratedRim):
    """Admit regularized corrections only with tool crossings and coherent support."""

    def __init__(self):
        super().__init__("regularized")
        self.used = 0

    def update(self, observation):
        super().update(observation)
        candidate = self.estimate
        self.estimate = 0.0
        if self.surface.reference is None or self.pairs.matches < 6 or self.pairs.crossings < 4:
            return
        depth = self.surface.reference - self.pairs.fit("regularized") * RAYS[:, 0]
        patch = depth[FOOTPRINT]
        known = patch[np.isfinite(patch)]
        if len(known) < 32:
            return
        near, center, far = np.percentile(known, [10, 50, 90])
        if abs(center) <= 0.011 and far - near <= 0.008:
            self.estimate = candidate
            self.used += 1
