"""Locked follow-up on fresh contact trials with an explicit damping reference."""

import argparse
import json
import platform
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mujoco as mj
import numpy as np
import scipy

from .depth import DepthStream
from .experiment import metrics, paired
from .simulate import HZ, SPRING, run
from .trial import (
    CLOCK,
    GAIN,
    HANDOFF,
    REGIMES,
    Controller,
    make_case,
    score,
    shared_ik,
)

ARMS = {
    "spring": ("spring", 0),
    "rim": ("rim", 0),
    "compensated": ("spring", 18),
    "combined": ("rim", 18),
    "low": ("rim", 12),
    "high": ("rim", 24),
}


class DampedController(Controller):
    def __init__(self, mode, damping):
        super().__init__(mode, GAIN, HANDOFF)
        self.damping = damping
        self.compression = 0.0

    def step(self, tick, nominal, travel, depth):
        if self.damping:
            k = SPRING / HZ
            self.compression = (self.damping * self.compression + k * max(0.0, nominal)) / (
                self.damping + k
            )
            nominal = min(0.0, nominal) + self.compression
        return super().step(tick, nominal, travel, depth)


def simulate_arm(case, arm, *, on_frame=None):
    mode, damping = ARMS[arm]
    control = DampedController(mode, damping)
    camera = DepthStream(case.seed, case.noise) if control.vision else None
    axial = np.empty(len(CLOCK))
    rows = run(
        feedback=False,
        surface=case.surface,
        ik=shared_ik(),
        motion=case.motion,
        controller=control,
        camera=camera,
        axial=axial,
        on_frame=on_frame,
    )
    return rows, control, camera, axial


def jobs():
    for k, regime in enumerate(REGIMES):
        for i in range(32):
            for arm in ARMS:
                yield regime, 94000 + 100 * k + i, arm


def evaluate(job):
    regime, seed, arm = job
    rows, _, _, axial = simulate_arm(make_case(seed, regime), arm)
    result = score(rows, axial)
    result.update(regime=regime, seed=seed, mode=arm)
    return result


def analyze(records):
    if [(r["regime"], r["seed"], r["mode"]) for r in records] != list(jobs()):
        raise ValueError("Incomplete paired experiment")
    result = {}
    for subset in ("pooled", *REGIMES):
        rows = {
            arm: [r for r in records if r["mode"] == arm and subset in ("pooled", r["regime"])]
            for arm in ARMS
        }
        result[subset] = {
            "metrics": {arm: metrics(rows[arm]) for arm in ARMS},
            "effects": {
                base: {
                    key: paired(rows[base], rows["combined"], key)
                    for key in ("mae_n", "touch_ms", "axial_n")
                }
                for base in ("spring", "rim", "compensated")
            },
        }
    p = result["pooled"]
    a, b = p["metrics"]["spring"], p["metrics"]["combined"]
    result["criteria"] = {
        "relative_reduction": 1 - b["mae_n"] / a["mae_n"] >= 0.20,
        "interval_positive": p["effects"]["spring"]["mae_n"]["interval"][0] > 0,
        "hold": b["hold_n"] - a["hold_n"] <= 0.025,
        "peak": b["peak_p95_n"] - a["peak_p95_n"] <= 0.15,
    }
    result["passed"] = all(result["criteria"].values())
    return result


def main():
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
        return
    if args.output.exists():
        parser.error("Use a fresh output path or --verify")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    records = []
    with ProcessPoolExecutor(args.workers) as pool:
        for i, row in enumerate(pool.map(evaluate, jobs()), 1):
            records.append(row)
            if i % 48 == 0:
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
    args.output.write_text(json.dumps(bundle, allow_nan=False, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
