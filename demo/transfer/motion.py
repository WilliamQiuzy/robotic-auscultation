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
        corrected = (ref - pairs.fit("paired") * RAYS[:, 0])[FOOTPRINT]
        known = corrected[np.isfinite(corrected)]
        if len(known) < 32:
            return
        near, far = np.percentile(known, [10, 90])
        if far - near <= 0.005 and abs(near) <= 0.009:
            self.trusted = True
            self.used += 1
            self.estimate = self.absolute.estimate
