"""Replay measured radial error fields in the existing synthetic contact task."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.ndimage import minimum_filter

from demo.contact.depth import LENGTHS
from demo.contact.experiment import metrics
from demo.contact.probe_trials import (
    Condition,
    Measurements,
    TrialController,
    condition,
)
from demo.contact.ray_calibration import CalibratedRim
from demo.contact.simulate import run
from demo.contact.trial import CLOCK, make_case, score, shared_ik

from .estimate import ReferenceBank
from .experiment import paired
from .sources import scenes

ARMS = ("spring", "ideal", "released", "paired", "regularized", "bank", "hybrid", "partial")
SITES = ((0.5, 0.5), (0.25, 0.25), (0.75, 0.25), (0.25, 0.75), (0.75, 0.75))


def patches(valid):
    """Greedily find five disjoint 11x11 patches based only on the validity mask."""
    safe = minimum_filter(valid.astype(np.uint8), 11, mode="constant").astype(bool)
    h, w = valid.shape
    for u, v in SITES:
        y, x = np.nonzero(safe)
        if not len(y):
            raise ValueError("Too few disjoint patches")
        i = np.argmin((x - u * (w - 1)) ** 2 + (y - v * (h - 1)) ** 2)
        row, col = int(y[i]), int(x[i])
        safe[max(0, row - 10) : row + 11, max(0, col - 10) : col + 11] = False
        yield row, col


def jobs(folder):
    calibration = scenes(folder, "S3")
    targets = scenes(folder, "S5")
    for i, (tool, scene) in enumerate(zip(calibration, targets, strict=True)):
        bank = ReferenceBank(calibration[:i] + calibration[i + 1 :])
        # The predictor sees only measured images. Reference ranges enter
        # the stress generator after prediction, never the estimator.
        correction = [bank.predict(s.depth, s.amplitude)["combined"] for s in (scene, tool)]
        errors = [s.depth[2] - s.reference for s in (scene, tool)]
        valid = np.logical_and.reduce(
            [
                np.isfinite(s.depth[2]) & (s.depth[2] > 0) & np.isfinite(s.reference) & (s.reference > 0)
                for s in (scene, tool)
            ]
        )
        for j, (row, col) in enumerate(patches(valid)):
            # Reindex to the simulator's 11x11 grid. Preserve radial magnitudes,
            # then convert radial errors to optical Z along the simulated rays.
            def extract(images, r=row, c=col):
                return np.array([a[r - 5 : r + 6, c - 5 : c + 6].ravel() for a in images]) / (
                    1000 * LENGTHS
                )

            fields = extract(errors)
            corrected = fields - extract(correction)
            for arm in ARMS:
                yield i, j, row, col, arm, fields, corrected


def evaluate(job):
    i, j, row, col, arm, fields, corrected = job
    seed = 152000 + 100 * i + j
    case = make_case(seed, "standard")
    mode = {"bank": "released", "hybrid": "paired", "partial": "regularized"}.get(arm, arm)
    base, tool = corrected if arm in ("bank", "hybrid", "partial") else fields
    field = Condition(base, condition("joint", seed).radius, tool - base, False)
    controller = TrialController(mode)
    stream = Measurements(case, field, mode) if controller.vision else None
    axial = np.empty(len(CLOCK))
    rows = run(
        feedback=False,
        surface=case.surface,
        ik=shared_ik(),
        motion=case.motion,
        controller=controller,
        camera=stream,
        axial=axial,
    )
    stats = score(rows, axial)
    if stats["touch_ms"] is None:
        stats["touch_ms"] = 7350
    vision = controller.vision
    rim = vision.surface if isinstance(vision, CalibratedRim) else vision
    stats.update(
        arm=arm,
        scene=i,
        site=j,
        row=row,
        col=col,
        seed=seed,
        registered=bool(rim and rim.reference is not None),
        saturated_ms=int(np.sum(abs(controller.trace[:3050, 0]) > 0.0109)),
    )
    return stats


def analyze(records):
    keys = [(i, j, a) for i in range(8) for j in range(5) for a in ARMS]
    if [(r["scene"], r["site"], r["arm"]) for r in records] != keys:
        raise ValueError("Incomplete replay")
    result = {}
    for a in ARMS:
        rows = [r for r in records if r["arm"] == a]
        result[a] = metrics(rows)
        result[a].update(
            registered=sum(r["registered"] for r in rows),
            saturated=sum(r["saturated_ms"] > 0 for r in rows),
            missed=sum(r["touch_ms"] == 7350 for r in rows),
            scene_ms=[
                float(np.mean([abs(r["touch_ms"]) for r in rows if r["scene"] == i])) for i in range(8)
            ],
        )
    effects = {
        a: paired(np.subtract(result[a]["scene_ms"], result["hybrid"]["scene_ms"]))
        for a in ("released", "paired", "bank")
    }
    return {
        "metrics": result,
        "effects": effects,
        "passed": all(e["interval"][0] > 0 for e in effects.values()),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--archives", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.verify:
        data = json.loads(args.output.read_text())
        if analyze(data["trials"]) != data["summary"]:
            raise ValueError("Inconsistent replay summary")
        print("Verified replay", len(data["trials"]))
    else:
        if not args.archives or args.output.exists():
            parser.error("Provide --archives and a new output path")
        with ProcessPoolExecutor(args.workers) as pool:
            trials = list(pool.map(evaluate, jobs(args.archives)))
        payload = json.dumps(
            {"trials": trials, "summary": analyze(trials)}, separators=(",", ":"), allow_nan=False
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x") as f:
            f.write(payload + "\n")
