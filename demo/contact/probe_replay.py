"""Offline transfer diagnostic on the separately rendered, stepped probe assembly."""

import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from .depth import FOOTPRINT, ORIGIN, PIXELS, RAYS, Registration
from .probe_trials import DELAY, READOUT, condition
from .ray_calibration import Pairs, intersections
from .simulate import FPS, HZ, TOOL, model_xml

# Center along the wrist axis, radius and thickness from render.py, in mm.
# Excludes the screws, guide bushings, spring, bevels, leads and wrist.
LAYERS = (
    np.array(
        [
            (155, 33, 7),
            (160, 26, 5),
            (168.5, 30, 14),
            (171, 31, 6),
            (176, 30, 4),
            (180, 26, 4),
            (184, 26.5, 4.5),
            (187, 26, 2),
        ]
    )
    * 0.001
)


def stepped(position, rotation):
    """Use the nearest nominal layer. Ignore grazing hits and layer seams."""
    o = (ORIGIN - position) @ rotation
    d = RAYS @ rotation
    a = np.sum(d[:, :2] ** 2, axis=1)
    b = d[:, :2] @ o[:2]
    z = np.full(len(d), np.inf)
    j = np.zeros_like(z)
    keep = np.zeros(len(d), dtype=bool)
    for center, r, height in LAYERS:
        lo = center - TOOL - height / 2
        hi = lo + height
        cap = (lo - o[2]) / d[:, 2]
        radius = np.linalg.norm(o[:2] + cap[:, None] * d[:, :2], axis=1)
        flat = (radius < r) & (cap < z)
        z[flat] = cap[flat]
        j[flat] = 0.0
        keep[flat] = radius[flat] < r - 0.001
        disc = b * b - a * (o[:2] @ o[:2] - r * r)
        root = np.sqrt(np.maximum(0, disc))
        side = (-b - root) / np.maximum(a, 1e-12)
        h = o[2] + d[:, 2] * side
        wall = (disc > 0) & (side < z) & (h > lo) & (h < hi)
        z[wall] = side[wall]
        j[wall] = -r / root[wall]
        keep[wall] = ((root > 0.31 * r) & (h > lo + 0.001) & (h < hi - 0.001))[wall]
    return np.where(keep, z, np.nan), j


def extract(run):
    from .film import read_frame

    states = np.load(run / "state.npy")
    model = mj.MjModel.from_xml_string(model_xml())
    data = mj.MjData(model)
    pad = data.body("pad")
    observations = []
    for frame in range(int((READOUT - DELAY) * FPS / HZ) + 1):
        row = states[round(frame * HZ / FPS)]
        data.qpos[:7], data.qpos[7] = row[7:], row[2]
        mj.mj_kinematics(model, data)
        pose = (pad.xpos, pad.xmat.reshape(3, 3))
        depth, _, _ = read_frame(run, frame)
        observations.append((depth[PIXELS[:, 1], PIXELS[:, 0]], intersections(*pose), stepped(*pose)))
    return observations


def diagnose(observations, bias):
    ref = Registration("rim")
    pairs = [Pairs(), Pairs()]
    for depth, *geometry in observations:
        ref.update(depth + bias)
        if ref.reference is not None:
            for fit, (z, j) in zip(pairs, geometry, strict=True):
                fit.observe(depth + bias, z, j)

    def measure(correction):
        corrected = ref.reference - correction * RAYS[:, 0]
        return float(1000 * (np.nanpercentile(corrected[FOOTPRINT], 10) + ref.estimate - ref.anchor))

    result = {"released": measure(0.0)}
    for fit, label in zip(pairs, ("cylinder", "stepped"), strict=True):
        result[label] = measure(fit.fit("paired"))
    return result


def report(observations):
    target = diagnose(observations, 0.0)["released"]
    fields = {"clean": 0.0, "plus": 0.003, "minus": -0.003}
    fields.update({str(s): condition("spatial", s).bias for s in range(121200, 121204)})
    errors = {
        name: {k: round(abs(v - target), 5) for k, v in diagnose(observations, b).items()}
        for name, b in fields.items()
    }
    return {"frames": len(observations), "error_mm": errors}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Seated replay with EXR depth and state.npy")
    print(json.dumps(report(extract(parser.parse_args().run)), indent=2, allow_nan=False))
