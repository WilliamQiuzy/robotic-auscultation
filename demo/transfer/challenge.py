"""Paired trajectory scheduling and summaries for the final two controller studies."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np

from demo.contact.experiment import metrics
from demo.contact.probe_trials import Condition, condition

from .experiment import paired
from .motion_experiment import evaluate


def keys(sizes, arms, first_seed):
    for k, (group, n) in enumerate(sizes.items()):
        for case in range(n):
            i, j = divmod(case, 5) if group in ("S4", "S5") else (case, 0)
            for arm in arms:
                yield group, i, j, first_seed + k * 1000 + case, arm


def jobs(bank, schedule):
    for group, i, j, seed, arm in schedule:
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


def summarize(records, sizes, arms, first_seed, candidate):
    if [(r["group"], r["scene"], r["site"], r["seed"], r["arm"]) for r in records] != list(
        keys(sizes, arms, first_seed)
    ):
        raise ValueError("Incomplete controller experiment")
    result = {}
    for group, n in sizes.items():
        scores = {}
        for arm in arms:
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
            a: paired(np.subtract(scores[a]["scene_ms"], scores[candidate]["scene_ms"]))
            for a in arms
            if a != candidate
        }
        result[group] = {"metrics": scores, "effects": effects}

    return result


def run_cli(description, analyze, jobs):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("output", type=Path)
    parser.add_argument("--archives", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.verify:
        data = json.loads(args.output.read_text())
        if analyze(data["trials"]) != data["summary"]:
            raise ValueError("Inconsistent controller summary")
        print("Verified controller records", len(data["trials"]))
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
