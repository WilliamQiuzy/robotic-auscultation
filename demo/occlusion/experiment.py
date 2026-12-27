"""Run or re-score fixed, repeated, held-out and disturbed contact replays."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .schedule import ARMS, INDEX, SOURCES, sites
from .trials import execute

STUDY = Path(__file__).resolve().parents[2] / "docs/data/transfer/support.json"


def run_site(site):
    calibration, prior = execute(site.prior_seed, "standard", site.field, "calibration")
    groups = {}
    for group in INDEX[2:] if site.fresh else INDEX[:2]:
        seed, field = site.case(group)
        regime = "shifted" if site.fresh else "standard"
        groups[group] = {arm: execute(seed, regime, field, arm, prior) for arm in ARMS[group]}
    return {
        "source": site.source,
        "scene": site.scene,
        "site": site.site,
        "fresh": site.fresh,
        "row": site.row,
        "col": site.col,
        "calibration": calibration,
        "groups": groups,
    }


def validate(records):
    previous = json.loads(STUDY.read_text())["trials"]
    ref = {
        (r["group"], r["scene"], r["site"]): r
        for r in previous
        if r["arm"] == "spring" and r["row"] is not None
    }
    expected = {(k, *v) for k in (False, True) for v in ref}
    if (
        len(records) != 160
        or {(r["fresh"], r["source"], r["scene"], r["site"]) for r in records} != expected
    ):
        raise ValueError("Missing or repeated camera site")
    occupied = set()
    for row in records:
        fresh = row["fresh"]
        original = ref[row["source"], row["scene"], row["site"]]
        seed = original["seed"] + (102000 if fresh else 0)
        if not fresh and any(row[key] != original[key] for key in ("row", "col")):
            raise ValueError("Fixed sites changed")
        for y in range(row["row"] - 5, row["row"] + 6):
            for x in range(row["col"] - 5, row["col"] + 6):
                key = (row["scene"], y, x)
                if key in occupied:
                    raise ValueError("Overlapping patches")
                occupied.add(key)
        if row["calibration"]["seed"] != 310000 + seed or row["calibration"]["arm"] != "calibration":
            raise ValueError("Incorrect calibration pass")
        if list(row["groups"]) != list(INDEX[2:] if fresh else INDEX[:2]):
            raise ValueError("Incomplete cohorts")
        for group, values in row["groups"].items():
            if list(values) != list(ARMS[group]):
                raise ValueError("Missing experimental arm")
            for arm, case in values.items():
                if case["arm"] != arm or case["seed"] != seed + (200000 if group == "repeat" else 0):
                    raise ValueError("Unpaired trajectory")
            if group == "original":
                for key in ("touch_ms", "mae_n", "axial_peak_n", "loss_ms", "hold_n", "peak_mm"):
                    if not np.isclose(values["spring"][key], original[key], atol=1e-8, rtol=0):
                        raise ValueError("Original spring scores changed")


def effect(a, b, indices):
    by_scene = (a - b).reshape(8, 5).mean(axis=1)
    ci = np.quantile(by_scene[indices].mean(axis=1), [0.05 / 12, 1 - 0.05 / 12])
    return {
        "mean": float(by_scene.mean()),
        "interval": ci.tolist(),
        "scenes": by_scene.tolist(),
        "wins": int(sum(a > b)),
        "scene_wins": int(sum(by_scene > 0)),
    }


def metrics(rows):
    def mean(key):
        return float(np.mean([r[key] for r in rows]))

    return {
        "timing_ms": float(np.mean([abs(r["touch_ms"]) for r in rows])),
        "mae_n": mean("mae_n"),
        "hold_n": mean("hold_n"),
        "axial_p95": float(np.percentile([r["axial_peak_n"] for r in rows], 95)),
        "loss_cases": sum(r["loss_ms"] > 0 for r in rows),
        "loss_ms": sum(r["loss_ms"] for r in rows),
        "misses": sum(r["touch_ms"] == 7350 for r in rows),
        "saturated": sum(r["near_limit"] for r in rows),
    }


def cohort(records, source, group, indices):
    selected = sorted(
        [r for r in records if r["source"] == source and group in r["groups"]],
        key=lambda r: (r["scene"], r["site"]),
    )
    arms = {arm: [r["groups"][group][arm] for r in selected] for arm in ARMS[group]}
    scores = {a: metrics(rows) for a, rows in arms.items()}
    times = {a: np.abs([r["touch_ms"] for r in rows]) for a, rows in arms.items()}
    effects = {a: effect(v, times["matched"], indices) for a, v in times.items() if a != "matched"}
    matched = arms["matched"]

    def count(key):
        return sum(r["mask"][key] for r in matched)

    bias = [r["bias"] for r in matched if r["bias"]]
    geometry = {
        "tool_precision": count("tool_correct") / max(1, count("tool")),
        "tool_recall": count("tool_correct") / max(1, count("hits")),
        "clear_precision": count("clear_correct") / max(1, count("clear")),
        "min_matches": min(r["matches"] for r in matched),
        "min_crossings": min(r["crossings"] for r in matched),
        "radius_mae_mm": float(np.mean([r["mask"]["radius_error_mm"] for r in matched])),
        "locked": sum(r["pre_touch"] for r in matched),
        "active": sum(r["pre_touch"] and r["visual_mm"] >= 0.1 for r in matched),
        "bias_cases": len(bias),
        "bias": {k: float(np.mean([r[k] for r in bias])) for k in bias[0] if k != "count"}
        if bias
        else {},
    }
    return {"metrics": scores, "effects": effects, "geometry": geometry}


def checks(row):
    s, m = row["metrics"]["spring"], row["metrics"]["matched"]
    d, g = row["effects"]["spring"], row["geometry"]
    return {
        "timing": m["timing_ms"] <= 0.75 * s["timing_ms"]
        and d["interval"][0] > 0
        and d["scene_wins"] >= 6,
        "active": g["active"] >= 36 and g["tool_precision"] >= 0.98 and g["clear_precision"] >= 0.98,
        "force": m["mae_n"] <= s["mae_n"] + 0.005 and m["axial_p95"] <= s["axial_p95"] + 0.15,
        "contact": m["misses"] == 0 and m["loss_cases"] <= s["loss_cases"] + 2,
    }


def analyze(records):
    validate(records)
    draws = np.random.default_rng(7013).integers(8, size=(30000, 8))
    summary = {}
    for source in SOURCES:
        results = {g: cohort(records, source, g, draws) for g in INDEX}
        for name in INDEX[:3]:
            results[name]["checks"] = checks(results[name])
        summary[source] = results
    primary = all(all(summary[s][g]["checks"].values()) for s in SOURCES for g in INDEX[:3])
    # The calibration-free and stationary-offset controls are distinct comparisons.
    contrast = all(
        summary[s][g]["effects"]["probe"]["interval"][0] > 0
        for s in SOURCES
        for g in ("original", "new")
    )
    drift = all(summary[s]["drift"]["effects"]["stored"]["interval"][0] > 0 for s in SOURCES)
    prior = [r["calibration"] for r in records]
    summary.update(
        calibration={"ready": sum(r["ready"] for r in prior), **metrics(prior)},
        primary=primary,
        contrast=contrast,
        drift=drift,
    )
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--archives", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.verify:
        bundle = json.loads(args.output.read_text())
        if analyze(bundle["records"]) != bundle["summary"]:
            raise ValueError("Summary mismatch")
        print("Verified all camera sites, paired arms, baseline scores and decisions")
        return
    if not args.archives or args.output.exists() or args.workers < 1:
        parser.error("Specify --archives, a positive worker count and a new output path")
    records = []
    with ProcessPoolExecutor(args.workers) as pool:
        for row in pool.map(run_site, sites(args.archives)):
            records.append(row)
            if len(records) % 10 == 0:
                print("Completed", len(records), "of 160 sites", flush=True)
    payload = json.dumps(
        {"records": records, "summary": analyze(records)}, separators=(",", ":"), allow_nan=False
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as f:
        f.write(payload + "\n")


if __name__ == "__main__":
    main()
