"""Run, archive or independently rescore the single-approach experiment."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from demo.occlusion.experiment import metrics

from .plan import BLIND, DATA, FOLLOWUP, OLD, PRIMARY, SOURCES, archive, jobs, occupied
from .trials import run_site

FAMILY = 2 * len(SOURCES) * len(PRIMARY)
TAIL = 0.05 / (2 * FAMILY)


def validate(stage, rows):
    confirmation = stage in ("confirmation", "followup")
    if stage not in ("replay", "confirmation", "followup"):
        raise ValueError("Unknown stage")
    expected = {
        (src, i, j, old)
        for src in SOURCES
        for i in range(8)
        for j in range(5)
        for old in ([False] if confirmation else [True, False])
    }
    historical = archive()
    used = occupied() if confirmation else None
    if stage == "followup":
        for v in json.loads((DATA / "first-visit/confirmation.json").read_text())[
            "records"
        ]:
            used[v["scene"]].add((v["row"], v["col"]))
    for r in rows:
        s, i, j = r["source"], r["scene"], r["site"]
        groups = r["groups"]
        key = (s, i, j, "new" in groups)
        if key not in expected:
            raise ValueError("Duplicate or unexpected site")
        expected.remove(key)
        if confirmation:
            seed = (
                (921000 if stage == "followup" else 911000)
                + 1000 * SOURCES.index(s)
                + i * 5
                + j
            )
            y, x = r["row"], r["col"]
            if not (5 <= y < 234 and 5 <= x < 315) or any(
                abs(a - y) <= 10 and abs(b - x) <= 10 for a, b in used[i]
            ):
                raise ValueError("Invalid or reused confirmation region")
            used[i].add((y, x))
            schedule = BLIND if stage == "confirmation" else FOLLOWUP
        else:
            previous = historical[key]
            seed = previous["calibration"]["seed"] - 310000
            if r["prior"] != previous["calibration"] or any(
                r[k] != previous[k] for k in ("row", "col")
            ):
                raise ValueError("Historical correspondence changed")
            schedule = {g: OLD[g] for g in previous["groups"]}
        if (
            r["prior"]["seed"] != seed + 310000
            or not r["prior"]["ready"]
            or r["prior"]["visual_mm"] != 0
        ):
            raise ValueError("Invalid preparation trial")
        if set(groups) != set(schedule):
            raise ValueError("Wrong schedule")
        for name, arms in groups.items():
            if set(arms) != set(schedule[name]):
                raise ValueError("Incomplete controller comparison")
            for arm, v in arms.items():
                if v["arm"] != arm or v["seed"] != seed + (
                    200000 if name == "repeat" else 0
                ):
                    raise ValueError("Unpaired trajectory")
                if (
                    v["visual_mm"] < 0
                    or not np.isfinite(
                        [v["mae_n"], v["visual_mm"], v["axial_peak_n"], v["touch_ms"]]
                    ).all()
                ):
                    raise ValueError("Invalid trial")
                if "start_ms" in v:
                    start = v["start_ms"]
                    if (start is not None and (start < 1880 or (start - 80) % 40)) or v[
                        "ready"
                    ] != (start is not None and start < v["touch_ms"] + 2650):
                        raise ValueError("Invalid causal ordering")
                # "static" freezes a newly triangulated patch here. The old
                # study used a previous contact in its frozen-pose ablation.
                if (
                    not confirmation
                    and arm in ("spring", "stored", "matched", "phase")
                    and arm in previous["groups"][name]
                ):
                    known = previous["groups"][name][arm]
                    if any(
                        v[k] != known[k]
                        for k in (
                            "touch_ms",
                            "loss_ms",
                            "mae_n",
                            "axial_peak_n",
                            "visual_mm",
                        )
                    ):
                        raise ValueError(
                            "Replay no longer matches the archived baseline"
                        )
            if stage == "followup":
                guard = arms["guarded"]
                if not (0 < guard["handoff_ms"] <= 3050):
                    raise ValueError("Invalid visual handoff")
                if name == "outage" and (
                    guard["visual_mm"] != 0
                    or guard["ready"]
                    or guard["rim_count"] != 0
                    or any(
                        guard[k] != arms["spring"][k]
                        for k in ("touch_ms", "loss_ms", "mae_n", "axial_peak_n")
                    )
                ):
                    raise ValueError("Unguarded outage")
            if "dark" in arms:
                a, b = arms["dark"], arms["spring"]
                if a["visual_mm"] != 0 or any(
                    a[k] != b[k]
                    for k in ("touch_ms", "mae_n", "loss_ms", "axial_peak_n")
                ):
                    raise ValueError("Dark image failed to fall back")
            if confirmation and arms["spring"] != groups["clean"]["spring"]:
                raise ValueError("Spring baseline changed")
    if expected:
        raise ValueError("Missing cases")


def comparison(rows, draws, candidate="live"):
    by_arm = {k: [r[k] for r in rows] for k in rows[0]}
    scores = {k: metrics(a) for k, a in by_arm.items()}
    live = by_arm[candidate]
    times = {k: np.abs([r["touch_ms"] for r in a]) for k, a in by_arm.items()}
    contrasts = {}
    for k, v in times.items():
        if k == candidate:
            continue
        gain = v - times[candidate]
        scene = gain.reshape(8, 5).mean(axis=1)
        bounds = np.quantile(scene[draws].mean(axis=1), [TAIL, 1 - TAIL])
        contrasts[k] = {
            "interval": bounds.tolist(),
            "mean": float(gain.mean()),
            "wins": int((gain > 0).sum()),
            "scene_wins": int((scene > 0).sum()),
            "scene_ms": scene.tolist(),
        }
    active = sum(r["ready"] and r["visual_mm"] >= 0.1 for r in live)

    def average(k):
        values = [r[k] for r in live if k in r]
        return float(np.mean(values)) if values else None

    summary = {
        "active": active,
        "effects": contrasts,
        "metrics": scores,
        "optics": {
            k: average(k)
            for k in (
                "raw_mm",
                "residual_mm",
                "drift_error_mm",
                "cap",
                "points",
                "rim_count",
            )
        },
        "flagged": sum(r["changed"] for r in live),
    }
    m = scores[candidate]
    checks = {"active": active >= 36, "no_misses": m["misses"] == 0}
    for name in ("spring", "stored"):
        ref = scores[name]
        e = contrasts[name]
        checks[name + "_timing"] = (
            m["timing_ms"] <= 0.8 * ref["timing_ms"]
            and e["scene_wins"] >= 6
            and e["interval"][0] > 0
        )
        checks[name + "_contact"] = (
            m["mae_n"] <= ref["mae_n"] + 0.005
            and m["axial_p95"] <= ref["axial_p95"] + 0.15
            and m["loss_cases"] <= ref["loss_cases"] + 2
        )
    summary["checks"] = checks
    return summary


def analyze(stage, rows):
    validate(stage, rows)
    draws = np.random.default_rng(8245).integers(8, size=(30000, 8))
    results = {}
    for source in SOURCES:
        groups = {}
        for name in {"replay": OLD, "confirmation": BLIND, "followup": FOLLOWUP}[stage]:
            batch = sorted(
                [r for r in rows if r["source"] == source and name in r["groups"]],
                key=lambda r: (r["scene"], r["site"]),
            )
            groups[name] = comparison(
                [r["groups"][name] for r in batch],
                draws,
                "guarded" if stage == "followup" else "live",
            )
        results[source] = groups
    if stage in ("confirmation", "followup"):
        results["pass"] = all(
            all(results[s][g]["checks"].values()) for s in SOURCES for g in PRIMARY
        )
    return results


def write_results(stage, rows, path):
    data = {"stage": stage, "records": rows, "summary": analyze(stage, rows)}
    payload = json.dumps(data, separators=(",", ":"), allow_nan=False)
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("x") as f:
        f.write(payload + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("replay", "confirmation", "followup"))
    parser.add_argument("path", type=Path)
    parser.add_argument("--archives", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.verify:
        data = json.loads(args.path.read_text())
        if (
            data["stage"] != args.stage
            or analyze(args.stage, data["records"]) != data["summary"]
        ):
            raise ValueError("Study mismatch")
        print(f"Verified {len(data['records'])} sites in {args.stage}")
        return
    if args.path.exists() or args.workers < 1 or args.archives is None:
        parser.error("Provide a new output path, positive workers and --archives")
    rows = []
    with ProcessPoolExecutor(args.workers) as pool:
        for record in pool.map(run_site, jobs(args.archives, args.stage)):
            rows.append(record)
            if len(rows) % 10 == 0:
                print(f"Completed {len(rows)} sites", flush=True)
    write_results(args.stage, rows, args.path)


if __name__ == "__main__":
    main()
