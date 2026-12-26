"""Reproduce or reanalyze the real-camera range-transfer experiments on CPU."""

import argparse
import json
import platform
from itertools import pairwise
from pathlib import Path

import numpy as np
import scipy

from .estimate import ReferenceBank, features
from .geometry import focal_profile, incidence
from .sources import ARCHIVES, MATERIALS, MHZ, PILOT, scenes
from .stage import BANDS, OFFSETS, material_means, overview, run

GROUPS = ("raw", "pixel", "half", "nearest", "distance", "weighted", "pooled", "combined")
RANGES = (0, 650, 850, 1050, 1250, 100000)
ANGLES = (0, 25, 45, 65, 91)


def bins(value, edges, errors, valid):
    result = []
    for low, high in pairwise(edges):
        use = valid & (value >= low) & (value < high)
        result.append(
            dict(
                low=low,
                n=int(use.sum()),
                **{k: float(np.mean(errors[k][use])) for k in GROUPS if use.any()},
            )
        )
    return result


def score(scene, bank, idx, focal):
    corrections = bank.predict(scene.depth, scene.amplitude)
    measured = scene.depth[2]
    valid = np.isfinite(scene.reference) & (scene.reference > 0) & np.isfinite(measured) & (measured > 0)
    if not valid.any():
        raise ValueError("Empty reference overlap")
    errors = {k: abs(measured - p - scene.reference) for k, p in corrections.items()}
    stats = {}
    for k, v in errors.items():
        diff = v[valid]
        stats[k] = {
            "mae": float(diff.mean()),
            "p95": float(np.percentile(diff, 95)),
            "over20": float(np.mean(diff > 20)),
        }
    _, feature_ok = features(scene.depth, scene.amplitude)
    return {
        "scene": idx,
        "pixels": int(valid.sum()),
        "features": int((valid & feature_ok).sum()),
        "same_ray": int((valid & feature_ok & bank.support.any(axis=0)).sum()),
        "metrics": stats,
        "ranges": bins(scene.reference, RANGES, errors, valid),
        "angles": {
            str(f): bins(incidence(scene.reference, f), ANGLES, errors, valid)
            for f in (round(0.8 * focal), focal, round(1.2 * focal))
        },
    }


def paired(delta):
    """Three simultaneous comparisons per experiment. Positive favors the proposal."""
    values = np.array(delta)
    if not np.isfinite(values).all():
        raise ValueError("Invalid comparison")
    indices = np.random.default_rng(4261).integers(len(values), size=(30000, len(values)))
    q = 0.05 / 6
    return {
        "mean": float(values.mean()),
        "wins": int((values > 0).sum()),
        "ties": int((values == 0).sum()),
        "interval": np.quantile(values[indices].mean(axis=1), [q, 1 - q]).tolist(),
    }


def summarize_scenes(rows):
    if [r["scene"] for r in rows] != list(range(8)):
        raise ValueError("Missing or duplicated scene")
    scores = {
        k: {
            stat: float(np.mean([r["metrics"][k][stat] for r in rows]))
            for stat in ("mae", "p95", "over20")
        }
        for k in rows[0]["metrics"]
    }
    delta = {
        k: paired([r["metrics"][k]["mae"] - r["metrics"]["combined"]["mae"] for r in rows])
        for k in scores
        if k != "combined"
    }
    checks = {
        "reduction": scores["combined"]["mae"] <= 0.9 * scores["raw"]["mae"],
        "intervals": all(delta[k]["interval"][0] > 0 for k in ("raw", "pixel", "nearest")),
        "tail": scores["combined"]["p95"] <= scores["raw"]["p95"] + 1,
    }

    def collapse(items):
        out = []
        for group in zip(*items, strict=True):
            enough = [r for r in group if r["n"] >= 200]
            entry = {"low": group[0]["low"], "scenes": len(enough), "n": sum(r["n"] for r in enough)}
            if enough:
                entry.update({k: float(np.mean([r[k] for r in enough])) for k in GROUPS})
            out.append(entry)
        return out

    return {
        "scores": scores,
        "effects": delta,
        "checks": checks,
        "passed": all(checks.values()),
        "ranges": collapse([r["ranges"] for r in rows]),
        "angles": {k: collapse([r["angles"][k] for r in rows]) for k in rows[0]["angles"]},
    }


def summarize_stage(records, materials):
    expected = [
        (m, pose, g, int(f), lo)
        for m in materials
        for g in OFFSETS
        for pose in range(13)
        for f in MHZ
        for lo, _ in BANDS
    ]
    if [(r["material"], r["pose"], r["gap"], r["mhz"], r["start"]) for r in records] != expected:
        raise ValueError("Missing, duplicated or reordered stage data")
    table = material_means(records, gap=50, mhz=80)
    if set(table) != set(materials):
        raise ValueError("Missing primary material")
    effects = {
        k: paired([v[k] - v["lookup_mm"] for v in table.values()])
        for k in ("raw_mm", "half_mm", "full_mm")
    }
    primary = overview(records, gap=50, mhz=80)
    checks = {
        "reduction": primary["lookup_mm"] <= 0.9 * primary["raw_mm"],
        "intervals": all(v["interval"][0] > 0 for v in effects.values()),
    }
    return {
        "primary": primary,
        "materials": table,
        "effects": effects,
        "checks": checks,
        "passed": all(checks.values()),
        "offsets": {
            f"{int(f)}MHz": {str(g): overview(records, gap=g, mhz=int(f)) for g in OFFSETS} for f in MHZ
        },
        "bands": {str(lo): overview(records, gap=50, mhz=80, start=lo) for lo, _ in BANDS},
        "poses": {str(i): overview(records, gap=50, mhz=80, pose=i) for i in range(13)},
    }


def analyze(data):
    pilot = data["pilot"]
    materials = PILOT if pilot else [m for m in MATERIALS if m not in PILOT]
    return {
        "stage": summarize_stage(data["stage"], materials),
        **{name: summarize_scenes(data[name]) for name in (("S3",) if pilot else ("S5", "S4"))},
    }


def generate(folder, pilot):
    calibration = scenes(folder, "S3")
    profile = focal_profile(calibration)
    focal = min(profile, key=lambda p: p[1])[0]
    data = {
        "pilot": pilot,
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
        },
        "digests": {k: v[1] for k, v in ARCHIVES.items() if not pilot or k in ("stage", "S3")},
        "focal_profile": profile,
        "focal": focal,
        "stage": run(folder, pilot),
    }
    if pilot:
        data["S3"] = [
            score(s, ReferenceBank(calibration[:i] + calibration[i + 1 :]), i, focal)
            for i, s in enumerate(calibration)
        ]
    else:
        bank = ReferenceBank(calibration)
        for name in ("S5", "S4"):
            data[name] = [score(s, bank, i, focal) for i, s in enumerate(scenes(folder, name))]
    data["summary"] = analyze(data)
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--archives", type=Path)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.verify:
        data = json.loads(args.output.read_text())
        if data["summary"] != analyze(data):
            raise ValueError("Inconsistent summary")
        print("Verified summaries", args.output)
        return
    if not args.archives or args.output.exists():
        parser.error("Use --archives and a new output path, or --verify")
    result = generate(args.archives, args.pilot)
    payload = json.dumps(result, separators=(",", ":"), allow_nan=False)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as f:
        f.write(payload + "\n")


if __name__ == "__main__":
    main()
