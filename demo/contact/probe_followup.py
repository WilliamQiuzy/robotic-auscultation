"""Independent follow-up combining partial bias transfer and bounded motion prediction."""

import argparse
import json
import platform
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mujoco as mj
import numpy as np
import scipy

from .experiment import metrics
from .probe_experiment import timing_difference
from .probe_trials import Measurements, TrialController, condition
from .simulate import run
from .stepped_experiment import SteppedRim, setup
from .trial import CLOCK, make_case, score, shared_ik

ARMS = ("released", "released_lead", "paired", "lead", "regularized", "combined")
CONDITIONS = ("joint", "transfer", "stepped_joint", "stepped_transfer")


class MotionLead:
    """Apply the same causal 160 ms extrapolation to different estimators."""

    def __init__(self, observer):
        self.observer = observer
        self.surface = getattr(observer, "surface", observer)
        self.history = deque(maxlen=7)
        self.estimate = 0.0

    def update(self, measurement):
        self.observer.update(measurement)
        self.estimate = self.observer.estimate
        if self.surface.reference is None:
            return
        self.history.append(self.surface.estimate - self.surface.anchor)
        if len(self.history) == 7:
            slope = np.arange(-3, 4) @ self.history / 28
            self.estimate += float(np.clip(4 * slope, -0.0015, 0.0015))


def controller_and_stream(case, field, arm, layered):
    if arm not in ARMS:
        raise ValueError(arm)
    mode = {"released_lead": "released", "combined": "regularized", "lead": "paired"}.get(arm, arm)
    if layered:
        control, camera = setup(case, field, "released" if mode == "released" else "paired")
        if mode == "regularized":
            control.vision = SteppedRim(mode)
    else:
        control = TrialController(mode)
        camera = Measurements(case, field, mode)
    if arm in ("released_lead", "lead", "combined"):
        control.vision = MotionLead(control.vision)
    return control, camera


def jobs():
    for index, group in enumerate(CONDITIONS):
        for i in range(40):
            for arm in ARMS:
                yield group, 139000 + 100 * index + i, arm


def evaluate(job):
    group, seed, arm = job
    case = make_case(seed, "standard")
    field = condition(group.removeprefix("stepped_"), seed)
    control, camera = controller_and_stream(case, field, arm, group.startswith("stepped_"))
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
    stats = score(rows, axial)
    if stats["touch_ms"] is None:
        stats["touch_ms"] = 7350
    stats.update(group=group, seed=seed, arm=arm)
    return stats


def analyze(records):
    if [(r["group"], r["seed"], r["arm"]) for r in records] != list(jobs()):
        raise ValueError("Unpaired follow-up")
    draws = np.random.default_rng(681).integers(40, size=(20000, 40))
    summary = {}
    for group in CONDITIONS:
        rows = {a: [r for r in records if r["group"] == group and r["arm"] == a] for a in ARMS}
        arms = {a: metrics(rows[a]) for a in ARMS}
        effects = {
            a: timing_difference(rows[a], rows["combined"], draws) for a in ARMS if a != "combined"
        }
        diff = np.array(
            [
                abs(a["touch_ms"]) - abs(b["touch_ms"])
                for a, b in zip(rows["released"], rows["combined"], strict=True)
            ]
        )
        bounds = np.percentile(diff[draws].mean(axis=1), [0.625, 99.375]).tolist()
        axial = {a: float(np.percentile([r["axial_peak_n"] for r in rows[a]], 95)) for a in ARMS}
        summary[group] = {
            "metrics": arms,
            "effects": effects,
            "axial_p95_n": axial,
            "released_98_75_ms": bounds,
            "passed": bounds[0] > 0
            and arms["combined"]["mae_n"] <= arms["released"]["mae_n"] + 0.005
            and axial["combined"] <= axial["released"] + 0.15,
        }
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.verify:
        data = json.loads(args.output.read_text())
        if data["summary"] != analyze(data["trials"]):
            raise ValueError("Summary mismatch")
        print("Verified", len(data["trials"]), "trial records")
    else:
        if args.output.exists():
            parser.error("Use a fresh path or --verify")
        records = []
        with ProcessPoolExecutor(args.workers) as pool:
            for i, row in enumerate(pool.map(evaluate, jobs()), 1):
                records.append(row)
                if i % 60 == 0:
                    print("Completed", i, flush=True)
        bundle = {
            "environment": {
                "python": platform.python_version(),
                "machine": platform.machine(),
                "numpy": np.__version__,
                "scipy": scipy.__version__,
                "mujoco": mj.__version__,
            },
            "trials": records,
            "summary": analyze(records),
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x") as f:
            f.write(json.dumps(bundle, allow_nan=False, separators=(",", ":")) + "\n")
