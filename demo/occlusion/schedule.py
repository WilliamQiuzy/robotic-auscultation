"""Recreate the original 80 cases, then reserve new sites without inspecting errors."""

from dataclasses import dataclass

import numpy as np

from demo.contact.depth import LENGTHS
from demo.contact.probe_trials import Condition, condition
from demo.transfer.replay import patches
from demo.transfer.sources import scenes
from demo.transfer.support_experiment import exclude, fields, valid

SOURCES = ("S4", "S5")
INDEX = ("original", "repeat", "new", "drift", "changed")
ARMS = {
    "original": (
        "spring",
        "relative",
        "phase",
        "pose",
        "probe",
        "stored",
        "static",
        "reversed",
        "matched",
    ),
    "repeat": ("spring", "phase", "stored", "matched"),
    "new": ("spring", "phase", "probe", "stored", "reversed", "matched"),
    "drift": ("spring", "stored", "matched"),
    "changed": ("spring", "matched"),
}


def fresh(folder, original):
    """Keep the union of all preceding sites out of the new evaluation."""
    scans = {k: scenes(folder, k) for k in ("S3", *SOURCES)}
    for i, tool in enumerate(scans["S3"]):
        allowed = valid(tool)
        for source in SOURCES:
            original_mask = valid(tool) & valid(scans[source][i])
            for _ in range(3 if source == "S5" else 1):
                used = list(patches(original_mask))
                exclude(original_mask, used)
                exclude(allowed, used)
            exclude(allowed, [original[source, i, j][:2] for j in range(5)])
        for source in SOURCES:
            target = scans[source][i]
            sites = list(patches(allowed & valid(target)))
            exclude(allowed, sites)
            for j, (y, x) in enumerate(sites):
                region = np.s_[y - 5 : y + 6, x - 5 : x + 6]
                a, b = [
                    (s.depth[2][region] - s.reference[region]).ravel() / (1000 * LENGTHS)
                    for s in (target, tool)
                ]
                yield (source, i, j), (int(y), int(x), a, b)


@dataclass(frozen=True)
class Site:
    source: str
    scene: int
    site: int
    row: int
    col: int
    seed: int
    prior_seed: int
    field: Condition
    fresh: bool

    def case(self, group):
        if group == "repeat":
            return self.seed + 200000, self.field
        if group not in ("drift", "changed"):
            return self.seed, self.field
        # A shared change in sensor offset cancels in a same-pixel difference.
        # A target-only shift deliberately violates the stable material assumption.
        rng = np.random.default_rng([self.seed, 17])
        shift = rng.choice([-1.0, 1.0]) * 0.004
        base = self.field.bias
        difference = self.field.difference
        if group == "drift":
            base = base + shift + rng.normal(0, 0.001, base.shape)
        else:
            base = base + shift
            difference = difference - shift
        return self.seed, Condition(base, self.field.radius, difference, False)


def sites(folder):
    original = dict(fields(folder))
    for new, bank in ((False, original), (True, dict(fresh(folder, original)))):
        for (source, i, j), (y, x, base, tool) in bank.items():
            seed = (287000 if new else 185000) + 1000 * SOURCES.index(source) + 5 * i + j
            radius = condition("joint", seed).radius
            yield Site(
                source, i, j, y, x, seed, 310000 + seed, Condition(base, radius, tool - base, False), new
            )
