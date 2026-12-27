"""Export derived masks and controller telemetry for the 80 original trajectories."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from demo.contact.depth import FOOTPRINT, PERIOD
from demo.contact.probe_trials import DELAY, TrialController
from demo.contact.simulate import HZ, TARGET, run
from demo.contact.trial import CLOCK, make_case, score, shared_ik

from .observer import Guidance
from .schedule import sites
from .trials import CaptureLog, InstrumentedCamera, execute


class Trace(CaptureLog):
    def __init__(self, prior):
        super().__init__("matched", prior)
        self.tiles = []
        self.pairs = np.zeros_like(FOOTPRINT)

    def update(self, observation):
        super().update(observation)
        s = self.obs
        if s.initial is not None and s.time <= Guidance.FREEZE and self.guidance.prior is not None:
            self.pairs = FOOTPRINT & np.isfinite(
                s.initial - s.tracker.bias - self.guidance.prior.contrast
            )
        # Low two bits are visibility. The next bit marks eligible matched rays.
        values = s.visible.astype(int) + 2 * s.tool_seen.astype(int) + 4 * self.pairs.astype(int)
        self.tiles.append("".join(map(str, values)))


def example(site):
    _, prior = execute(site.prior_seed, "standard", site.field, "calibration")
    case = make_case(site.seed, "standard")
    stream = InstrumentedCamera(case, site.field)
    control = TrialController("paired")
    log = Trace(prior)
    control.vision = log
    axial = np.empty(len(CLOCK))
    rows = run(
        feedback=False,
        surface=case.surface,
        ik=shared_ik(),
        motion=case.motion,
        controller=control,
        camera=stream,
        axial=axial,
    )
    ticks = np.arange(len(log.tiles)) * PERIOD + DELAY
    state = score(rows, axial)
    return {
        "seed": site.seed,
        "touch_ms": state["touch_ms"],
        "freeze_ms": DELAY + round(HZ * log.guidance.freeze)
        if log.guidance.freeze is not None
        else None,
        "masks": log.tiles,
        "visual_mm": np.round(1000 * control.trace[ticks, 0], 4).tolist(),
        "position_mm": np.round(1000 * (rows[ticks, 4] - TARGET[0]), 3).tolist(),
        "force_n": np.round(rows[ticks, 1], 5).tolist(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--archives", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.output.exists() or args.workers < 1:
        parser.error("Supply a new output path and a positive worker count")
    with ProcessPoolExecutor(args.workers) as pool:
        traces = list(pool.map(example, (s for s in sites(args.archives) if not s.fresh)))
    data = {"period": PERIOD, "delay": DELAY, "traces": traces}
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("x") as f:
        f.write(json.dumps(data, separators=(",", ":"), allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
