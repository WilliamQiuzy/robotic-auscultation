"""Challenge the two-anchor rule on shared, unequal and measured offsets."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np

from demo.contact.experiment import metrics
from demo.contact.probe_trials import Condition, condition

from .experiment import paired
from .motion_experiment import evaluate, fields_for

ARMS = ("spring", "released", "paired", "regularized", "half_motion", "guarded", "split")
SIZES = {"joint": 80, "transfer": 80, "variable": 80, "uniform": 40, "S4": 40}


def keys():
    for k, (group, size) in enumerate(SIZES.items()):
        for case in range(size):
            i, j = divmod(case, 5) if group == "S4" else (case, 0)
            seed = 171000 + k * 1000 + case
            for arm in ARMS:
                yield group, i, j, seed, arm


def jobs(folder):
    fields = {(i, j): (y, x, errors) for i, j, y, x, errors, _ in fields_for(folder, True, "S4")}
    for group, i, j, seed, arm in keys():
        y = x = None
        if group == "S4":
            y, x, (base, tool) = fields[i, j]
            field = Condition(base, condition("joint", seed).radius, tool - base, False)
        elif group == "variable":
            rng = np.random.default_rng([seed, 8])
            field = replace(condition("joint", seed), difference=rng.uniform(-0.005, 0.005))
        else:
            field = condition(group, seed)
        yield group, i, j, seed, arm, field, y, x


def analyze(records):
    if [(r["group"], r["scene"], r["site"], r["seed"], r["arm"]) for r in records] != list(keys()):
        raise ValueError("Incomplete split experiment")
    result = {}
    for group, n in SIZES.items():
        scores = {}
        for arm in ARMS:
            rows = [r for r in records if r["arm"] == arm and r["group"] == group]
            times = np.abs([r["touch_ms"] for r in rows])
            scores[arm] = dict(
                metrics(rows),
                scene_ms=times.reshape(8 if group == "S4" else n, -1).mean(axis=1).tolist(),
                accepted=sum(bool(r["abs_updates"]) for r in rows),
                saturated=sum(r["saturated"] for r in rows),
                missed=sum(r["touch_ms"] == 7350 for r in rows),
                axial_p95=float(np.percentile([r["axial_peak_n"] for r in rows], 95)),
            )
        effects = {
            a: paired(np.subtract(scores[a]["scene_ms"], scores["split"]["scene_ms"]))
            for a in ARMS
            if a != "split"
        }
        result[group] = {"metrics": scores, "effects": effects}

    def difference(group, comparator, key="timing_ms"):
        table = result[group]["metrics"]
        return table["split"][key] - table[comparator][key]

    checks = {
        "transfer": result["transfer"]["effects"]["guarded"]["interval"][0] > 0
        and difference("transfer", "guarded") <= -20,
        "variable": result["variable"]["effects"]["guarded"]["interval"][0] > 0,
        "joint": difference("joint", "paired") <= 15,
        "S4": difference("S4", "spring") <= 10,
        "waveform": all(difference(k, "guarded", "mae_n") <= 0.005 for k in SIZES if k != "uniform"),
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
            raise ValueError("Inconsistent split summary")
        print("Verified split records", len(data["trials"]))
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
