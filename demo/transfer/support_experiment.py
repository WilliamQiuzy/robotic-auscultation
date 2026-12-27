"""Test observation support before sending a visual correction to the controller."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np

from demo.contact.depth import LENGTHS
from demo.contact.experiment import metrics
from demo.contact.probe_trials import Condition, condition

from .experiment import paired
from .motion_experiment import evaluate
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


def keys():
    for k, (group, n) in enumerate(SIZES.items()):
        for case in range(n):
            i, j = divmod(case, 5) if group in ("S4", "S5") else (case, 0)
            for arm in ARMS:
                yield group, i, j, 181000 + k * 1000 + case, arm


def jobs(folder):
    bank = dict(fields(folder))
    for group, i, j, seed, arm in keys():
        y = x = None
        if group in ("S4", "S5"):
            y, x, base, tool = bank[group, i, j]
            field = Condition(base, condition("joint", seed).radius, tool - base, False)
        elif group == "variable":
            rng = np.random.default_rng([seed, 8])
            field = replace(condition("joint", seed), difference=rng.uniform(-0.005, 0.005))
        else:
            field = condition(group, seed)
        yield group, i, j, seed, arm, field, y, x


def analyze(records):
    if [(r["group"], r["scene"], r["site"], r["seed"], r["arm"]) for r in records] != list(keys()):
        raise ValueError("Incomplete support experiment")
    result = {}
    for group, n in SIZES.items():
        scores = {}
        for arm in ARMS:
            rows = [r for r in records if r["group"] == group and r["arm"] == arm]
            units = 8 if group in ("S4", "S5") else n
            times = np.abs([r["touch_ms"] for r in rows]).reshape(units, -1)
            scores[arm] = dict(
                metrics(rows),
                scene_ms=times.mean(axis=1).tolist(),
                accepted=sum(bool(r["abs_updates"]) for r in rows),
                saturated=sum(r["saturated"] for r in rows),
                missed=sum(r["touch_ms"] == 7350 for r in rows),
                axial_p95=float(np.percentile([r["axial_peak_n"] for r in rows], 95)),
            )
        effects = {
            a: paired(np.subtract(scores[a]["scene_ms"], scores["supported"]["scene_ms"]))
            for a in ARMS
            if a != "supported"
        }
        result[group] = {"metrics": scores, "effects": effects}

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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--archives", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.verify:
        data = json.loads(args.output.read_text())
        if analyze(data["trials"]) != data["summary"]:
            raise ValueError("Inconsistent support summary")
        print("Verified support records", len(data["trials"]))
    else:
        if not args.archives or args.output.exists():
            parser.error("Supply --archives and a new output path")
        trials = []
        with ProcessPoolExecutor(args.workers) as pool:
            for n, trial in enumerate(pool.map(evaluate, jobs(args.archives)), 1):
                trials.append(trial)
                if n % 140 == 0:
                    print("Completed", n, flush=True)
        payload = json.dumps(
            {"trials": trials, "summary": analyze(trials)}, separators=(",", ":"), allow_nan=False
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x") as out:
            out.write(payload + "\n")
