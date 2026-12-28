"""Exploratory paired re-evaluation of the guard on previously seen sites."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from .plan import BLIND, DATA, confirmation, inputs
from .trials import simulate


def evaluate(site):
    results = {}
    for group in BLIND:
        seed, regime, field, options = inputs(site, group)
        results[group] = simulate(seed, regime, field, "guarded", **options)
    return {
        "source": site.source,
        "scene": site.scene,
        "site": site.site,
        "groups": results,
    }


def validate(rows):
    ref = json.loads((DATA / "first-visit/confirmation.json").read_text())["records"]
    if len(rows) != 80:
        raise ValueError("Missing trials")
    for new, old in zip(rows, ref, strict=True):
        if any(new[k] != old[k] for k in ("source", "site", "scene")) or set(
            new["groups"]
        ) != set(BLIND):
            raise ValueError("Mismatched site or condition")
        for g, v in new["groups"].items():
            spring = old["groups"][g]["spring"]
            if v["seed"] != spring["seed"] or v["arm"] != "guarded":
                raise ValueError("Unpaired")
            if g == "outage" and (
                v["visual_mm"]
                or any(
                    v[k] != spring[k]
                    for k in ("touch_ms", "loss_ms", "mae_n", "axial_peak_n")
                )
            ):
                raise ValueError("Missing rim changed outcome")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--archives", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.output.exists() or args.workers < 1:
        parser.error("Use a new output path and positive worker count")
    with ProcessPoolExecutor(args.workers) as pool:
        rows = list(pool.map(evaluate, confirmation(args.archives)))
    validate(rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as f:
        f.write(json.dumps(rows, allow_nan=False, separators=(",", ":")) + "\n")
