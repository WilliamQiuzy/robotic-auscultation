"""Post-hoc sensitivity to translating the target error field before calibration."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from demo.contact.depth import LENGTHS
from demo.contact.probe_trials import Condition
from demo.transfer.sources import scenes
from demo.transfer.support_experiment import valid

from .experiment import effect, metrics
from .schedule import SOURCES, sites
from .trials import execute


def displaced(site, image, distance):
    """Start from a deterministic direction and test only reference coverage."""
    mask = valid(image)
    for step in range(4):
        dy, dx = ((0, 1), (1, 0), (0, -1), (-1, 0))[(site.seed + step) % 4]
        y = site.row + dy * distance
        x = site.col + dx * distance
        region = np.s_[y - 5 : y + 6, x - 5 : x + 6]
        if mask[region].shape == (11, 11) and mask[region].all():
            target = (image.depth[2][region] - image.reference[region]).ravel() / (1000 * LENGTHS)
            return y, x, target
    raise ValueError("Missing full shifted field")


def jobs(folder):
    targets = {source: scenes(folder, source) for source in SOURCES}
    for site in sites(folder):
        for distance in (1, 3):
            yield site, distance, *displaced(site, targets[site.source][site.scene], distance)


def run_job(job):
    site, distance, y, x, target = job
    original = site.field
    tool = original.bias + original.difference
    cal, prior = execute(
        site.prior_seed,
        "standard",
        Condition(target, original.radius, tool - target, False),
        "calibration",
    )
    regime = "shifted" if site.fresh else "standard"
    rows = {a: execute(site.seed, regime, original, a, prior) for a in ("matched", "stored")}
    return {
        "source": site.source,
        "scene": site.scene,
        "site": site.site,
        "fresh": site.fresh,
        "distance": distance,
        "row": y,
        "col": x,
        "calibration": cal,
        **rows,
    }


def analyze(records, main):
    ref = {(r["source"], r["fresh"], r["scene"], r["site"]): r for r in main["records"]}
    expected = {(d, *key) for key in ref for d in (1, 3)}
    if len(records) != 320:
        raise ValueError("Missing registration results")
    groups = {}
    for r in records:
        key = (r["source"], r["fresh"], r["scene"], r["site"])
        base = ref[key]
        expected.remove((r["distance"], *key))
        shift = sorted(abs(r[k] - base[k]) for k in ("row", "col"))
        if shift != [0, r["distance"]] or r["calibration"] != base["calibration"]:
            raise ValueError("Calibration trajectory or displacement changed")
        old = base["groups"]["new" if r["fresh"] else "original"]
        if any(r[a]["seed"] != old["spring"]["seed"] or r[a]["arm"] != a for a in ("matched", "stored")):
            raise ValueError("Trajectory mismatch")
        name = f"{key[0]}-{'new' if key[1] else 'original'}-{r['distance']}"
        groups.setdefault(name, []).append(dict(r, spring=old["spring"], aligned=old["matched"]))
    summary = {}
    # Exploratory, with the same bootstrap convention as the main study.
    draws = np.random.default_rng(7013).integers(8, size=(30000, 8))
    for key, items in groups.items():
        items.sort(key=lambda r: (r["scene"], r["site"]))
        scores = {a: metrics([r[a] for r in items]) for a in ("spring", "aligned", "matched", "stored")}
        spring, matched = [np.abs([r[a]["touch_ms"] for r in items]) for a in ("spring", "matched")]
        summary[key] = {"metrics": scores, "spring_effect": effect(spring, matched, draws)}
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--archives", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    main = json.loads(args.results.read_text())
    if args.verify:
        results = json.loads(args.output.read_text())
        if results["summary"] != analyze(results["records"], main):
            raise ValueError("Inconsistent summary")
        print("Verified 320 registration perturbations")
    else:
        if args.output.exists() or not args.archives or args.workers < 1:
            parser.error("Supply archives, positive workers and a new output path")
        with ProcessPoolExecutor(args.workers) as pool:
            records = []
            for row in pool.map(run_job, jobs(args.archives)):
                records.append(row)
                if len(records) % 80 == 0:
                    print("Completed", len(records), flush=True)
        payload = json.dumps(
            {"records": records, "summary": analyze(records, main)},
            separators=(",", ":"),
            allow_nan=False,
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x") as f:
            f.write(payload + "\n")
