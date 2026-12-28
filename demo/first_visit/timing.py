"""Time causal estimator updates on recorded packets. Exclude simulation and I/O."""

import argparse
import json
import platform
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from demo.contact.depth import PERIOD
from demo.contact.probe_trials import TrialController
from demo.contact.simulate import run
from demo.contact.trial import make_case, shared_ik

from .control import FirstVisit
from .plan import confirmation, inputs
from .rig import CAP
from .sensor import StripeCamera


class Recorder(FirstVisit):
    def __init__(self):
        super().__init__()
        self.data = []

    def update(self, packet):
        super().update(packet)
        self.data.append((packet, self.estimate))


def stream(site):
    seed, regime, field, options = inputs(site, "ramp")
    case = make_case(seed, regime)
    control = TrialController("paired")
    control.vision = rec = Recorder()
    run(
        feedback=False,
        surface=case.surface,
        ik=shared_ik(),
        motion=case.motion,
        controller=control,
        camera=StripeCamera(case, field, **options),
    )
    return rec.data


def benchmark(folder, repeats):
    streams = [stream(s) for s in confirmation(folder) if s.scene == s.site == 0]
    stats = []
    for cycle in range(repeats + 1):
        for records in streams:
            live = FirstVisit()
            for packet, expected in records:
                start = perf_counter_ns()
                live.update(packet)
                dt = perf_counter_ns() - start
                if live.estimate != expected:
                    raise ValueError("Packet replay changed the visual correction")
                if cycle:
                    stats.append((packet.frame, dt / 1e6))
    frames, ms = np.asarray(stats).T
    fit = ms[frames == CAP.stop - 1]
    return {
        "machine": platform.machine(),
        "python": platform.python_version(),
        "repeats": repeats,
        "updates": len(ms),
        "median_ms": float(np.median(ms)),
        "p95_ms": float(np.percentile(ms, 95)),
        "p99_ms": float(np.percentile(ms, 99)),
        "worst_ms": float(np.max(ms)),
        "fit_p95_ms": float(np.percentile(fit, 95)),
        "over_period": int((ms >= PERIOD).sum()),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archives", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=20)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("A positive repeat count is required")
    print(json.dumps(benchmark(args.archives, args.repeats), indent=2))
