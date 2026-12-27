"""Test full, half and guarded relative motion on new trajectories and error patches."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from demo.contact.depth import LENGTHS
from demo.contact.experiment import metrics
from demo.contact.probe_trials import (
    Condition,
    Measurements,
    TrialController,
    condition,
)
from demo.contact.simulate import run
from demo.contact.trial import CLOCK, make_case, score, shared_ik

from .estimate import ReferenceBank
from .experiment import paired
from .motion import GuardedRim, RelativeRim, SplitRim, SupportedRim
from .replay import patches
from .sources import scenes

METHODS = ("spring", "released", "paired", "full_motion", "half_motion", "guarded")
EXTRA = ("bank", "hybrid", "bank_guarded")
COHORTS = ("measured", "joint", "transfer")


def fields_for(folder, pilot, source="S5"):
    calibration = scenes(folder, "S3")
    for i, (tool, scene) in enumerate(zip(calibration, scenes(folder, source), strict=True)):
        bank = ReferenceBank(calibration[:i] + calibration[i + 1 :])
        predictions = [bank.predict(s.depth, s.amplitude)["combined"] for s in (scene, tool)]
        errors = [s.depth[2] - s.reference for s in (scene, tool)]
        valid = np.logical_and.reduce(
            [
                np.isfinite(s.depth[2]) & (s.depth[2] > 0) & np.isfinite(s.reference) & (s.reference > 0)
                for s in (scene, tool)
            ]
        )
        used = list(patches(valid))
        if pilot:
            sites = used
        else:
            # Hold out every pixel in the initial five patches. Repeat twice
            # to sample additional regions without judging their error.
            sites = []
            for _ in range(2):
                for y, x in used:
                    valid[y - 5 : y + 6, x - 5 : x + 6] = False
                used = list(patches(valid))
                sites.extend(used)
        for j, (y, x) in enumerate(sites):

            def project(values, r=y, c=x):
                return np.array([v[r - 5 : r + 6, c - 5 : c + 6].ravel() for v in values]) / (
                    1000 * LENGTHS
                )

            yield i, j, int(y), int(x), project(errors), project(predictions)


def jobs(folder, pilot):
    for i, j, y, x, errors, prediction in fields_for(folder, pilot):
        seed = (152000 if pilot else 163000) + i * 100 + j
        for arm in METHODS + EXTRA:
            corrected = arm in EXTRA
            base, tool = errors - prediction if corrected else errors
            yield (
                "measured",
                i,
                j,
                seed,
                arm,
                Condition(base, condition("joint", seed).radius, tool - base, False),
                y,
                x,
            )
    if not pilot:
        for k, group in enumerate(COHORTS[1:]):
            for i in range(40):
                seed = 164000 + k * 100 + i
                for arm in METHODS:
                    yield group, i, 0, seed, arm, condition(group, seed), None, None


def evaluate(job):
    group, i, j, seed, arm, field, y, x = job
    case = make_case(seed, "standard")
    mode = {
        "full_motion": "released",
        "half_motion": "released",
        "guarded": "paired",
        "split": "paired",
        "supported": "regularized",
        "bank_guarded": "paired",
        "bank": "released",
        "hybrid": "paired",
    }.get(arm, arm)
    control = TrialController(mode)
    if arm in ("full_motion", "half_motion"):
        control.vision = RelativeRim(1.0 if arm == "full_motion" else 0.5)
    if arm in ("guarded", "bank_guarded"):
        control.vision = GuardedRim()
    if arm == "split":
        control.vision = SplitRim()
    if arm == "supported":
        control.vision = SupportedRim()
    camera = Measurements(case, field, mode) if control.vision else None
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
    result = score(rows, axial)
    if result["touch_ms"] is None:
        result["touch_ms"] = 7350
    result.update(
        group=group,
        scene=i,
        site=j,
        seed=seed,
        arm=arm,
        row=y,
        col=x,
        abs_updates=getattr(control.vision, "used", None),
        saturated=bool(np.any(abs(control.trace[:3050, 0]) > 0.0109)),
    )
    return result


def keys(pilot):
    for i in range(8):
        for j in range(5 if pilot else 10):
            for arm in METHODS + EXTRA:
                yield "measured", i, j, (152000 if pilot else 163000) + i * 100 + j, arm
    if not pilot:
        for k, group in enumerate(COHORTS[1:]):
            for i in range(40):
                for arm in METHODS:
                    yield group, i, 0, 164000 + k * 100 + i, arm


def analyze(records, pilot):
    if [(r["group"], r["scene"], r["site"], r["seed"], r["arm"]) for r in records] != list(keys(pilot)):
        raise ValueError("Incomplete experiment")
    result = {}
    for group in ("measured",) if pilot else COHORTS:
        arms = METHODS + EXTRA if group == "measured" else METHODS
        table = {}
        for arm in arms:
            rows = [r for r in records if r["group"] == group and r["arm"] == arm]
            table[arm] = metrics(rows)
            table[arm].update(
                saturated=sum(r["saturated"] for r in rows),
                missed=sum(r["touch_ms"] == 7350 for r in rows),
                axial_p95=float(np.percentile([r["axial_peak_n"] for r in rows], 95)),
                accepted=sum(bool(r["abs_updates"]) for r in rows),
                scene_ms=[
                    float(np.mean([abs(r["touch_ms"]) for r in rows if r["scene"] == i]))
                    for i in range(8 if group == "measured" else 40)
                ],
            )
        effects = {
            a: paired(np.subtract(table[a]["scene_ms"], table["guarded"]["scene_ms"]))
            for a in arms
            if a != "guarded"
        }
        result[group] = {"metrics": table, "effects": effects}
    if not pilot:
        base = result["measured"]
        spring = base["metrics"]["spring"]
        guarded = base["metrics"]["guarded"]
        criteria = {
            "transfer": all(base["effects"][a]["interval"][0] > 0 for a in ("paired", "hybrid")),
            "timing": guarded["timing_ms"] <= spring["timing_ms"] + 10,
            "waveform": guarded["mae_n"] <= spring["mae_n"] + 0.005,
            "axial": guarded["axial_p95"] <= spring["axial_p95"] + 0.15,
            "retention": result["joint"]["metrics"]["guarded"]["timing_ms"]
            <= result["joint"]["metrics"]["paired"]["timing_ms"] + 10,
        }
        result.update(criteria=criteria, passed=all(criteria.values()))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--archives", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.verify:
        data = json.loads(args.output.read_text())
        if analyze(data["trials"], data["pilot"]) != data["summary"]:
            raise ValueError("Inconsistent motion summary")
        print("Verified motion records", len(data["trials"]))
    else:
        if not args.archives or args.output.exists():
            parser.error("Provide --archives and a new output path")
        with ProcessPoolExecutor(args.workers) as pool:
            trials = []
            for n, record in enumerate(pool.map(evaluate, jobs(args.archives, args.pilot)), 1):
                trials.append(record)
                if n % 120 == 0:
                    print("Completed", n, flush=True)
        payload = json.dumps(
            {"trials": trials, "summary": analyze(trials, args.pilot), "pilot": args.pilot},
            separators=(",", ":"),
            allow_nan=False,
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x") as f:
            f.write(payload + "\n")
