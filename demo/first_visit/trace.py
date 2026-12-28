"""Export the first site per camera for each confirmation condition."""

import argparse
import base64
import json
from pathlib import Path

import numpy as np

from demo.contact.depth import PERIOD
from demo.contact.probe_trials import DELAY, TrialController
from demo.contact.simulate import run
from demo.contact.trial import CLOCK, HANDOFF, make_case, score, shared_ik

from .control import FirstVisit
from .guard import GuardedController, Witnessed
from .plan import BLIND, FOLLOWUP, confirmation, inputs
from .rig import CAP, COLUMNS, ROWS, SWEEP, program
from .sensor import StripeCamera


def mm(value):
    return round(float(value) * 1000, 4) if np.isfinite(value) else None


class FrameRecorder:
    def __init__(self):
        super().__init__()
        self.frames = []

    def update(self, packet):
        super().update(packet)
        image = (
            None
            if packet.image is None
            else base64.b64encode(packet.image.tobytes()).decode("ascii")
        )
        i = packet.frame
        phase = (
            "sweep"
            if i < len(SWEEP)
            else "cap"
            if i in CAP
            else "rim"
            if i >= CAP.stop
            else "off"
        )
        self.frames.append(
            {
                "phase": phase,
                "image": image,
                "raw": mm(self.raw[-1]) if self.raw else None,
                "rim": mm(self.optical[-1]) if self.optical else None,
                "bias": mm(self.bias) if self.first is not None else None,
                "angle": round(float(program(i)[0]), 6) if image is not None else None,
                "cap": len(self.angles),
            }
        )


class Trace(FrameRecorder, FirstVisit):
    pass


class GuardedTrace(FrameRecorder, Witnessed):
    pass


def example(site, group, reference):
    seed, regime, field, settings = inputs(site, group)
    case = make_case(seed, regime)
    camera = StripeCamera(case, field, **settings)
    guarded = reference["arm"] == "guarded"
    control = GuardedController() if guarded else TrialController("paired")
    control.vision = log = GuardedTrace() if guarded else Trace()
    axial = np.empty(len(CLOCK))
    rows = run(
        feedback=False,
        surface=case.surface,
        ik=shared_ik(),
        motion=case.motion,
        controller=control,
        camera=camera,
        axial=axial,
    )
    output = score(rows, axial)
    if output["touch_ms"] != reference["touch_ms"] or not np.isclose(
        output["mae_n"], reference["mae_n"], rtol=0, atol=1e-8
    ):
        raise ValueError("Trace does not reproduce corresponding trial")
    for i, record in enumerate(log.frames):
        tick = i * PERIOD + DELAY
        if tick >= HANDOFF:
            raise ValueError("Late image")
        record.update(
            cmd=mm(control.trace[tick, 0]), force=round(float(rows[tick, 1]), 5)
        )
    return {
        "source": site.source,
        "seed": seed,
        "group": group,
        "touch": 2650 + output["touch_ms"],
        "frames": log.frames,
    }


def export(folder, bundle):
    data = json.loads(bundle.read_text())
    rows = data["records"]
    followup = data["stage"] == "followup"
    lookup = {r["source"]: r for r in rows if r["scene"] == r["site"] == 0}
    records = []
    for site in confirmation(folder, followup=followup):
        if site.scene == site.site == 0:
            for group in FOLLOWUP if followup else BLIND:
                live = lookup[site.source]["groups"][group][
                    "guarded" if followup else "live"
                ]
                records.append(example(site, group, live))
    return {
        "traces": records,
        "period": PERIOD,
        "delay": DELAY,
        "rows": len(ROWS),
        "cols": len(COLUMNS),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--archives", required=True, type=Path)
    parser.add_argument("--confirmation", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Select a new trace path")
    payload = json.dumps(
        export(args.archives, args.confirmation), allow_nan=False, separators=(",", ":")
    )
    with args.output.open("x") as f:
        f.write(payload + "\n")
