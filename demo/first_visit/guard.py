"""Restrict optical authority to witnessed motion before spring compression."""

import numpy as np

from demo.contact.probe_trials import TrialController

from .control import FirstVisit


class Witnessed(FirstVisit):
    def update(self, packet):
        previous, last = self.first, self.estimate
        super().update(packet)
        # Until three recent independent observations support motion there
        # is no absolute correction. Never start on a depth-only extrapolation.
        if np.isfinite(self.optical[-5:]).sum() < 3:
            self.first = previous
            self.estimate = last


class GuardedController(TrialController):
    def __init__(self):
        super().__init__("paired")
        self.vision = Witnessed()

    def step(self, tick, nominal, travel, depth):
        # Freeze the visual component, never the spring integrator. No force
        # labels or simulator contact flag are available at this boundary.
        if tick < self.handoff and travel > 0.00015:
            self.handoff = tick
        return super().step(tick, nominal, travel, depth)
