"""Fixed replay cohorts. Sample locations depend on validity and coverage only."""

import json
from pathlib import Path

import numpy as np

from demo.contact.depth import LENGTHS
from demo.contact.probe_trials import Condition, condition
from demo.occlusion.schedule import SOURCES, Site, sites
from demo.transfer.replay import patches
from demo.transfer.sources import scenes
from demo.transfer.support_experiment import exclude, valid

DATA = Path(__file__).resolve().parents[2] / "docs/data"
CORE = ("spring", "stored", "matched", "live")
OLD = {
    "original": CORE + ("phase", "nominal", "static", "rim", "tof", "dark"),
    "repeat": CORE,
    "new": CORE,
    "changed": CORE,
    "drift": CORE,
}
PRIMARY = ("clean", "constant", "ramp", "early")
BLIND = {
    "clean": CORE + ("phase", "nominal", "rim", "tof"),
    "constant": CORE,
    "ramp": CORE + ("phase", "rim", "tof"),
    "early": CORE,
    "mount": CORE + ("nominal",),
    "outage": CORE,
    "late": CORE,
}


FOLLOWUP = {
    name: ("spring", "stored", "matched", "guarded") for name in (*PRIMARY, "outage")
}


def archive():
    data = json.loads((DATA / "occlusion/results.json").read_text())["records"]
    return {(v["source"], v["scene"], v["site"], v["fresh"]): v for v in data}


def occupied():
    """Mask the union of all earlier studies, including translated calibration windows."""
    used = [set() for _ in range(8)]
    previous = archive()
    for v in previous.values():
        used[v["scene"]].add((v["row"], v["col"]))
    for name in ("replay", "motion", "split"):
        for v in json.loads((DATA / f"transfer/{name}.json").read_text())["trials"]:
            if v["arm"] == "spring" and v["row"] is not None:
                used[v["scene"]].add((v["row"], v["col"]))
    for v in json.loads((DATA / "occlusion/registration.json").read_text())["records"]:
        used[v["scene"]].add((v["row"], v["col"]))
    for v in json.loads((DATA / "occlusion/alignment.json").read_text())["records"]:
        base = previous[v["source"], v["scene"], v["site"], v["fresh"]]
        dy, dx = v["shift"]
        used[v["scene"]].add((base["row"] + dy, base["col"] + dx))
    return used


def confirmation(folder, *, followup=False):
    old = occupied()
    if followup:
        for v in json.loads((DATA / "first-visit/confirmation.json").read_text())[
            "records"
        ]:
            old[v["scene"]].add((v["row"], v["col"]))
    scans = {k: scenes(folder, k) for k in ("S3", *SOURCES)}
    for i, tool in enumerate(scans["S3"]):
        allowed = valid(tool)
        exclude(allowed, old[i])
        for nr, source in enumerate(SOURCES):
            target = scans[source][i]
            chosen = list(patches(allowed & valid(target)))
            exclude(allowed, chosen)
            for j, (y, x) in enumerate(chosen):
                region = np.s_[y - 5 : y + 6, x - 5 : x + 6]
                a, b = [
                    (v.depth[2][region] - v.reference[region]).ravel()
                    / (1000 * LENGTHS)
                    for v in (target, tool)
                ]
                seed = (921000 if followup else 911000) + nr * 1000 + i * 5 + j
                field = Condition(a, condition("joint", seed).radius, b - a, False)
                yield Site(source, i, j, y, x, seed, seed + 310000, field, True)


def jobs(folder, stage):
    if stage in ("confirmation", "followup"):
        for s in confirmation(folder, followup=stage == "followup"):
            yield s, stage, None
    else:
        prior = archive()
        for s in sites(folder):
            yield s, stage, prior[s.source, s.scene, s.site, s.fresh]


def settings(seed, group):
    # Intrinsic ToF perturbations are in optical metres. Independent of policy.
    rng = np.random.default_rng([seed, 754])
    direction = float(rng.choice([-1, 1]))
    size = direction * float(rng.uniform(0.002, 0.006))
    if group == "ramp":
        return {
            "ramp": size,
            "window": (int(rng.integers(760, 1301)), int(rng.integers(1580, 2021))),
        }
    if group == "late":
        return {"ramp": direction * 0.004, "window": (2160, 2200)}
    if group == "early":
        return {"ramp": direction * 0.004, "window": (120, 360)}
    if group == "mount":
        return {"jitter": 0.0015}
    if group == "outage":
        return {"ramp": size, "window": (1000, 1800), "loss": True}
    return {}


def inputs(site, group):
    regime = "shifted" if site.fresh else "standard"
    seed, field = site.case("changed" if group == "constant" else group)
    return seed, regime, field, settings(seed, group)
