"""Compare registration to identical rays on original offsets and a new diagonal disturbance."""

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
from .registration import displaced
from .schedule import SOURCES, sites
from .trials import execute

CONDITIONS = ("same", "one", "three", "diagonal")


def diagonal(site, image):
    mask = valid(image)
    for step in range(4):
        dy, dx = ((2, 2), (2, -2), (-2, -2), (-2, 2))[(site.seed + step) % 4]
        y, x = site.row + dy, site.col + dx
        region = np.s_[y - 5 : y + 6, x - 5 : x + 6]
        if mask[region].shape == (11, 11) and mask[region].all():
            return y, x, (image.depth[2][region] - image.reference[region]).ravel() / (1000 * LENGTHS)
    raise ValueError("Missing diagonal coverage")


def jobs(folder):
    scans = {s: scenes(folder, s) for s in SOURCES}
    for site in sites(folder):
        image = scans[site.source][site.scene]
        yield site, "same", site.row, site.col, site.field.bias
        for name, d in (("one", 1), ("three", 3)):
            yield site, name, *displaced(site, image, d)
        if site.fresh:
            yield site, "diagonal", *diagonal(site, image)


def run_job(job):
    site, name, y, x, target = job
    field = site.field
    reference = (
        field
        if name == "same"
        else Condition(target, field.radius, field.bias + field.difference - target, False)
    )
    _, prior = execute(site.prior_seed, "standard", reference, "calibration")
    regime = "shifted" if site.fresh else "standard"
    seed = site.seed
    controls = {}
    if name == "diagonal":
        seed += 400000
        rng = np.random.default_rng([seed, 313])
        # Shared electronic drift, plus target-specific changes that differ by pixel.
        common = rng.choice([-0.004, 0.004]) + rng.normal(0, 0.001, 121)
        material = rng.normal(0, 0.002, 121)
        field = Condition(
            field.bias + common + material, field.radius, field.difference - material, False
        )
        controls = {a: execute(seed, regime, field, a, prior) for a in ("spring", "matched", "stored")}
    result = execute(seed, regime, field, "registered", prior)
    return {
        "source": site.source,
        "scene": site.scene,
        "site": site.site,
        "fresh": site.fresh,
        "condition": name,
        "shift": [y - site.row, x - site.col],
        "registered": result,
        **controls,
    }


def analyze(records, main, misaligned):
    originals = {(r["fresh"], r["source"], r["scene"], r["site"]): r for r in main["records"]}
    translated = {
        (r["fresh"], r["source"], r["scene"], r["site"], r["distance"]): r for r in misaligned["records"]
    }
    expected = {(*key, c) for key in originals for c in CONDITIONS if key[0] or c != "diagonal"}
    buckets = {}
    for r in records:
        key = (r["fresh"], r["source"], r["scene"], r["site"])
        name = r["condition"]
        expected.remove((*key, name))
        old = originals[key]
        base = old["groups"]["new" if key[0] else "original"]
        if name == "diagonal":
            if sorted(map(abs, r["shift"])) != [2, 2]:
                raise ValueError("Incorrect diagonal displacement")
            row = r
        else:
            new = base if name == "same" else translated[(*key, 1 if name == "one" else 3)]
            dy, dx = (0, 0) if name == "same" else (new["row"] - old["row"], new["col"] - old["col"])
            if r["shift"] != [dy, dx]:
                raise ValueError("Wrong reference position")
            row = {**r, "spring": base["spring"], "matched": new["matched"], "stored": new["stored"]}
        seed = base["spring"]["seed"] + (400000 if name == "diagonal" else 0)
        if any(
            row[a]["seed"] != seed or row[a]["arm"] != a
            for a in ("spring", "matched", "stored", "registered")
        ):
            raise ValueError("Unpaired trials")
        label = f"{key[1]}-{'new' if key[0] else 'original'}-{name}"
        buckets.setdefault(label, []).append(row)
    if expected:
        raise ValueError("Incomplete registration challenge")
    summaries = {}
    draws = np.random.default_rng(7013).integers(8, size=(30000, 8))
    for name, items in buckets.items():
        items.sort(key=lambda r: (r["scene"], r["site"]))
        arms = ("spring", "stored", "matched", "registered")
        scores = {a: metrics([r[a] for r in items]) for a in arms}
        timings = {a: np.abs([r[a]["touch_ms"] for r in items]) for a in arms}
        effects = {a: effect(timings[a], timings["registered"], draws) for a in arms[:-1]}
        correct = sum(r["registered"]["predicted"] == r["shift"] for r in items)
        active = sum(r["registered"]["pre_touch"] and r["registered"]["visual_mm"] >= 0.1 for r in items)
        report = {"metrics": scores, "effects": effects, "correct": correct, "active": active}
        if name.endswith("diagonal"):
            reg, ref = scores["registered"], scores["spring"]
            report["checks"] = {
                "matching": correct >= 36 and active >= 36,
                "spring": reg["timing_ms"] <= 0.75 * ref["timing_ms"]
                and effects["spring"]["interval"][0] > 0,
                "unregistered": effects["matched"]["interval"][0] > 0,
                "force": reg["mae_n"] <= ref["mae_n"] + 0.005
                and reg["axial_p95"] <= ref["axial_p95"] + 0.15,
                "contact": reg["misses"] == 0 and reg["loss_cases"] <= ref["loss_cases"] + 2,
            }
        summaries[name] = report
    return summaries


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--archives", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    main = json.loads((args.folder / "results.json").read_text())
    misaligned = json.loads((args.folder / "registration.json").read_text())
    output = args.folder / "alignment.json"
    if args.verify:
        data = json.loads(output.read_text())
        if analyze(data["records"], main, misaligned) != data["summary"]:
            raise ValueError("Summary mismatch")
        print("Verified 560 registration tests")
    else:
        if not args.archives or output.exists() or args.workers < 1:
            parser.error(
                "Supply --archives, positive workers and a results folder without alignment.json"
            )
        records = []
        with ProcessPoolExecutor(args.workers) as pool:
            for row in pool.map(run_job, jobs(args.archives)):
                records.append(row)
                if len(records) % 80 == 0:
                    print("Completed", len(records), flush=True)
        payload = json.dumps(
            {"records": records, "summary": analyze(records, main, misaligned)},
            separators=(",", ":"),
            allow_nan=False,
        )
        with output.open("x") as f:
            f.write(payload + "\n")
