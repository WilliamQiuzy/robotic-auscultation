"""Test observation support before sending a visual correction to the controller."""

import numpy as np

from demo.contact.depth import LENGTHS

from . import challenge
from .replay import patches
from .sources import scenes

ARMS = ("spring", "paired", "regularized", "guarded", "split", "supported")
SIZES = {"joint": 80, "transfer": 80, "variable": 80, "uniform": 40, "S4": 40, "S5": 40}


def valid(scene):
    z, r = scene.depth[2], scene.reference
    return np.isfinite(z) & (z > 0) & np.isfinite(r) & (r > 0)


def exclude(mask, sites):
    for y, x in sites:
        mask[y - 5 : y + 6, x - 5 : x + 6] = False


def fields(folder):
    groups = {name: scenes(folder, name) for name in ("S3", "S4", "S5")}
    for i, tool in enumerate(groups["S3"]):
        allowed = valid(tool)
        # Rebuild old sites from validity alone. Both target sets shared the
        # same S3 frames. Exclude the union on all three grids before sampling.
        for source, batches in (("S5", 3), ("S4", 1)):
            original = valid(tool) & valid(groups[source][i])
            for _ in range(batches):
                used = list(patches(original))
                exclude(original, used)
                exclude(allowed, used)
        for source in ("S4", "S5"):
            target = groups[source][i]
            sites = list(patches(allowed & valid(target)))
            exclude(allowed, sites)
            for j, (y, x) in enumerate(sites):
                patch = np.s_[y - 5 : y + 6, x - 5 : x + 6]
                base, cover = [
                    (s.depth[2][patch] - s.reference[patch]).ravel() / (1000 * LENGTHS)
                    for s in (target, tool)
                ]
                yield (source, i, j), (int(y), int(x), base, cover)


FIRST_SEED = 181000


def jobs(folder):
    return challenge.jobs(dict(fields(folder)), challenge.keys(SIZES, ARMS, FIRST_SEED))


def analyze(records):
    result = challenge.summarize(records, SIZES, ARMS, FIRST_SEED, "supported")

    def diff(group, comparator, key="timing_ms"):
        table = result[group]["metrics"]
        return table["supported"][key] - table[comparator][key]

    checks = {
        "transfer": result["transfer"]["effects"]["guarded"]["interval"][0] > 0
        and diff("transfer", "guarded") <= -20,
        "variable": result["variable"]["effects"]["guarded"]["interval"][0] > 0,
        "joint": diff("joint", "paired") <= 15,
        "uniform": diff("uniform", "paired") <= 15,
        "S4": diff("S4", "spring") <= 10,
        "S5": diff("S5", "spring") <= 10,
        "waveform": all(diff(k, "guarded", "mae_n") <= 0.005 for k in SIZES),
        "regularized": all(
            diff(k, "regularized") <= 10 for k in ("joint", "transfer", "variable", "uniform")
        ),
    }
    result.update(criteria=checks, passed=all(checks.values()))
    return result


if __name__ == "__main__":
    challenge.run_cli(__doc__, analyze, jobs)
