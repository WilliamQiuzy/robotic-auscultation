"""Estimate translation of a previous surface correction from relative depth structure."""

from dataclasses import replace

import numpy as np

from demo.contact.depth import LENGTHS

from .observer import AXIS, Guidance

RANGE_TO_X = AXIS / LENGTHS
LIMIT = 3
SIDE = 2 * LIMIT + 1


def shifts(ray_values):
    """Translate the target map on the sensor lattice. Never wrap a border."""
    image = ray_values.reshape(11, 11)
    padded = np.pad(image, LIMIT, constant_values=np.nan)
    windows = np.lib.stride_tricks.sliding_window_view(padded, image.shape)
    return windows[::-1, ::-1].reshape(SIDE**2, 11, 11)


def align(current, record):
    # Convert the axial estimates to radial distances before shifting pixels.
    earlier = shifts(record.surface_error / RANGE_TO_X)
    residual = (current / RANGE_TO_X).reshape(11, 11) - earlier
    gradients = np.hstack([np.diff(residual, axis=k).reshape(SIDE**2, -1) for k in (1, 2)])
    supported = np.isfinite(gradients).sum(axis=1) >= 80
    costs = np.full(SIDE**2, np.inf)
    costs[supported] = np.nanmedian(abs(gradients[supported]), axis=1)
    i, j = np.argsort(costs)[:2]
    if not np.isfinite(costs[j]) or costs[i] > 0.004 or costs[j] <= 1.5 * costs[i]:
        return None, None
    offset = (int(i // SIDE) - LIMIT, int(i % SIDE) - LIMIT)
    if offset == (0, 0):
        return record, offset
    # The target pattern moved. Keep the probe record in camera coordinates.
    anchor = earlier[i].ravel() * RANGE_TO_X
    return replace(record, initial=anchor - record.shift + record.contact), offset


class RegisteredGuidance(Guidance):
    def __init__(self, prior):
        super().__init__("matched", prior)
        self.processed = False
        self.offset = None

    def update(self, observation):
        super().update(observation)
        if not self.processed and self.obs.initial is not None:
            self.processed = True
            if self.prior is not None:
                self.prior, self.offset = align(self.obs.initial, self.prior)
