"""Run or verify paired, held-out calibration trials with no external geometry assets."""

import argparse
import json
import platform
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mujoco as mj
import numpy as np
import scipy

from .experiment import metrics
from .probe_trials import ARMS, GROUPS, simulate


def jobs(development):
    start, n = (121000, 4) if development else (127000, 40)
    for index, group in enumerate(GROUPS):
        for seed in range(start + 100 * index, start + 100 * index + n):
            for arm in ARMS:
                yield group, seed, arm


def evaluate(job):
    return simulate(*job)[0]


def outcomes(rows):
    result = metrics(rows)
    result.update(
        missed=sum(r["touch_ms"] == 7350 for r in rows),
        median_ms=float(np.median([abs(r["touch_ms"]) for r in rows])),
        worst_ms=max(abs(r["touch_ms"]) for r in rows),
        axial_p95_n=float(np.percentile([r["axial_peak_n"] for r in rows], 95)),
        worst_axial_n=max(r["axial_peak_n"] for r in rows),
        offset_error_mm=float(np.mean([r["offset_error_mm"] for r in rows])),
    )
    if "crossings" in rows[0]:
        result.update(
            {
                key: float(np.mean([r[key] for r in rows]))
                for key in ("matches", "crossings", "radius_error_mm")
            }
        )
    return result


def timing_difference(reference, proposed, draws):
    delta = np.array(
        [abs(a["touch_ms"]) - abs(b["touch_ms"]) for a, b in zip(reference, proposed, strict=True)]
    )
    return {
        "mean_ms": float(delta.mean()),
        "interval_ms": np.percentile(delta[draws].mean(axis=1), [1.25, 98.75]).tolist(),
        "wins": int((delta > 0).sum()),
        "ties": int((delta == 0).sum()),
        "losses": int((delta < 0).sum()),
    }


def analyze(records, development):
    if [(r["group"], r["seed"], r["arm"]) for r in records] != list(jobs(development)):
        raise ValueError("Missing, reordered, duplicated or unpaired trial")
    result = {}
    n = 4 if development else 40
    draws = np.random.default_rng(681).integers(n, size=(20000, n))
    for group in GROUPS:
        rows = {a: [r for r in records if r["group"] == group and r["arm"] == a] for a in ARMS}
        result[group] = {
            "metrics": {a: outcomes(rows[a]) for a in ARMS},
            "effects": {
                a: timing_difference(rows[a], rows["paired"], draws) for a in ARMS if a != "paired"
            },
        }
    if not development:
        main = result["joint"]
        ref, paired = (main["metrics"][a] for a in ("released", "paired"))
        criteria = {
            "reduction_20pct": paired["timing_ms"] <= 0.8 * ref["timing_ms"],
            "released_interval": main["effects"]["released"]["interval_ms"][0] > 0,
            "affine_improvement": main["effects"]["affine"]["mean_ms"] > 0,
            "affine_interval": main["effects"]["affine"]["interval_ms"][0] > 0,
            "waveform": paired["mae_n"] - ref["mae_n"] <= 0.005,
            "axial_peak": paired["axial_p95_n"] - ref["axial_p95_n"] <= 0.15,
        }
        result.update(criteria=criteria, passed=all(criteria.values()))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--verify", action="store_true", help="Recompute summaries from recorded outcomes"
    )
    parser.add_argument("--development", action="store_true", help="Run the pilot cohort instead")
    args = parser.parse_args()
    if args.verify:
        bundle = json.loads(args.output.read_text())
        if bundle["summary"] != analyze(bundle["trials"], bundle["development"]):
            raise ValueError("Summary mismatch. Check the recorded NumPy version.")
        print("Verified", len(bundle["trials"]), "trial records")
        return
    if args.output.exists():
        parser.error("Use a fresh output path or --verify")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    records = []
    with ProcessPoolExecutor(args.workers) as pool:
        for i, row in enumerate(pool.map(evaluate, jobs(args.development)), 1):
            records.append(row)
            if i % 48 == 0:
                print("Completed", i, row["group"], flush=True)
    bundle = {
        "environment": {
            "python": platform.python_version(),
            "machine": platform.machine(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "mujoco": mj.__version__,
        },
        "development": args.development,
        "trials": records,
        "summary": analyze(records, args.development),
    }
    with args.output.open("x") as f:
        f.write(json.dumps(bundle, allow_nan=False, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
