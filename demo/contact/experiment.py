"""Run or reanalyze the paired RobotCam experiment. No licensed assets required."""

import argparse
import hashlib
import json
import platform
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import mujoco as mj
import numpy as np
import scipy

from .trial import GAIN, HANDOFF, MODES, REGIMES, make_case, score, simulate

GAINS = (18, 35, 50, 70, 90, 120, 150, 180)
STOPS = (2050, 2400, 2650, 3050, 8050)


def cases(development):
    base, n = (1100, 4) if development else (82000, 32)
    return [(regime, base + 100 * k + i) for k, regime in enumerate(REGIMES) for i in range(n)]


def evaluate(job):
    region, seed, mode, gain, stop, blind = job
    case = make_case(seed, region)
    if blind:
        case = replace(case, noise=replace(case.noise, blackout=(0, 10000)))
    rows, controller, camera, axial = simulate(case, mode, gain, stop)
    result = score(rows, axial)
    result.update(seed=seed, regime=region, mode=mode, gain=gain, stop_ms=stop, blind=blind)
    if camera:
        result["blocked_frames"] = sum(camera.blocked)
        result["updates"] = controller.vision.accepted
    return result


def jobs(development):
    for regime, seed in cases(development):
        if development:
            for gain in GAINS:
                yield regime, seed, "spring", gain, 0, False
            for stop in STOPS:
                yield regime, seed, "rim", GAIN, stop, False
        else:
            for mode in MODES:
                yield regime, seed, mode, GAIN, HANDOFF, False
            if seed % 100 < 2:
                yield regime, seed, "rim", GAIN, HANDOFF, True


def validate(records, development):
    keys = [(r["regime"], r["seed"], r["mode"], r["gain"], r["stop_ms"], r["blind"]) for r in records]
    if keys != list(jobs(development)):
        raise ValueError("Missing, reordered, duplicated or unpaired trials")
    for row in records:
        if row["touch_ms"] is None:
            raise ValueError("No touch. Retain the trial and explicitly report missing timing.")
        if row["blind"]:
            baseline = next(r for r in records if r["seed"] == row["seed"] and r["mode"] == "spring")
            if any(
                abs(row[k] - baseline[k]) > 1e-9
                for k in ("mae_n", "peak_n", "hold_n", "touch_ms", "axial_n")
            ):
                raise ValueError("Camera outage changed the spring baseline")


def metrics(rows):
    result = {
        key: float(np.mean([r[key] for r in rows]))
        for key in ("mae_n", "hold_n", "axial_n", "axial_hold_n")
    }
    result.update(
        timing_ms=float(np.mean([abs(r["touch_ms"]) for r in rows])),
        peak_p95_n=float(np.percentile([r["peak_n"] for r in rows], 95)),
        worst_peak_n=max(r["peak_n"] for r in rows),
        max_travel_mm=max(r["peak_mm"] for r in rows),
        loss_cases=sum(r["loss_ms"] > 0 for r in rows),
    )
    return result


def development_table(records):
    validate(records, True)
    table = {}
    for mode, key, settings in [("spring", "gain", GAINS), ("rim", "stop_ms", STOPS)]:
        table[mode] = {
            str(s): metrics([r for r in records if r["mode"] == mode and r[key] == s]) for s in settings
        }
    return table


def paired(a, b, key):
    def series(rows):
        values = np.asarray([row[key] for row in rows])
        return abs(values) if key == "touch_ms" else values

    delta = series(a) - series(b)
    rng = np.random.default_rng(7701)
    blocks = []
    for region in REGIMES:
        within = delta[[r["regime"] == region for r in a]]
        if len(within):
            blocks.append(rng.choice(within, (10000, len(within))).mean(axis=1))
    interval = np.percentile(np.mean(blocks, axis=0), [2.5, 97.5])
    return {
        "reduction": float(delta.mean()),
        "interval": interval.tolist(),
        "wins": int(np.sum(delta > 0)),
        "ties": int(np.sum(delta == 0)),
        "n": len(delta),
    }


def analyze(records):
    validate(records, False)
    result = {}
    for subset in ("pooled", *REGIMES):
        rows = {
            mode: [
                r
                for r in records
                if r["mode"] == mode and not r["blind"] and subset in ("pooled", r["regime"])
            ]
            for mode in MODES
        }
        summary = {mode: metrics(rows[mode]) for mode in MODES}
        effects = {
            key: paired(rows["spring"], rows["rim"], key) for key in ("mae_n", "touch_ms", "axial_n")
        }
        result[subset] = {"metrics": summary, "effects": effects}
    p = result["pooled"]
    a, b = (p["metrics"][k] for k in ("spring", "rim"))
    result["criteria"] = {
        "relative_reduction": 1 - b["mae_n"] / a["mae_n"] >= 0.20,
        "interval_positive": p["effects"]["mae_n"]["interval"][0] > 0,
        "hold": b["hold_n"] - a["hold_n"] <= 0.025,
        "peak": b["peak_p95_n"] - a["peak_p95_n"] <= 0.15,
    }
    result["passed"] = all(result["criteria"].values())
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--development", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--verify", action="store_true", help="Recompute all summaries from saved trials"
    )
    args = parser.parse_args()
    method = development_table if args.development else analyze
    if args.verify:
        bundle = json.loads(args.output.read_text())
        if bundle["summary"] != method(bundle["trials"]):
            raise ValueError("Inconsistent experiment summary")
        print("Verified", len(bundle["trials"]), "trial records")
        return
    if args.output.exists():
        parser.error("Use a fresh output path or --verify")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tasklist = list(jobs(args.development))
    records = []
    with ProcessPoolExecutor(args.workers) as pool:
        for i, record in enumerate(pool.map(evaluate, tasklist), 1):
            records.append(record)
            if i % 48 == 0 or i == len(tasklist):
                print(i, "/", len(tasklist), flush=True)
    sources = {}
    for name in ("experiment", "trial", "depth", "simulate", "robotcam"):
        sources[name] = hashlib.sha256(Path(__file__).with_name(name + ".py").read_bytes()).hexdigest()
    bundle = {
        "environment": {
            "python": platform.python_version(),
            "machine": platform.machine(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "mujoco": mj.__version__,
        },
        "sources": sources,
        "trials": records,
    }
    args.output.write_text(json.dumps(bundle, allow_nan=False) + "\n")
    bundle["summary"] = method(records)
    args.output.write_text(json.dumps(bundle, allow_nan=False, separators=(",", ":")) + "\n")
    print("Recorded", args.output)


if __name__ == "__main__":
    main()
