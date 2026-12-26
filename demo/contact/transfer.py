"""Evaluate the frozen estimator on rendered optical depth and a separate local shirt patch."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import mujoco as mj
import numpy as np

from .damping import simulate_arm
from .depth import CORE, PIXELS, RIM, Registration
from .experiment import cases, metrics
from .film import read_frame
from .simulate import DURATION, FPS, HZ
from .trial import MODES, make_case, score, simulate


def rendered_motion(run):
    observations = []
    visible = []
    for frame in range(DURATION * FPS):
        depth, metadata, _ = read_frame(run, frame)
        observations.append(depth[PIXELS[:, 1], PIXELS[:, 0]])
        visible.append(metadata["visible"])
    estimates = {}
    for mode in ("frozen", "center", "rim"):
        observer = Registration(mode)
        shifts = []
        for depth in observations:
            observer.update(depth)
            shifts.append(observer.estimate - observer.anchor)
        estimates[mode] = np.array(shifts)
    # Only evaluation reads displacement, with the same clock as the renderer.
    states = np.load(run / "state.npy")
    wall = states[np.rint(np.arange(len(observations)) * HZ / FPS).astype(int), 3]
    truth = wall - wall[:9].mean()
    blocked = ~np.array(visible)
    if not blocked.any() or blocked[:9].any():
        raise ValueError("Expected the seated replay with a clear initialization followed by occlusion")
    return {
        "frames": len(observations),
        "blocked_frames": int(blocked.sum()),
        "blocked_mae_mm": {
            mode: float(np.mean(abs(s[blocked] - truth[blocked])) * 1000)
            for mode, s in estimates.items()
        },
        "blocked_max_mm": {
            mode: float(np.max(abs(s[blocked] - truth[blocked])) * 1000) for mode, s in estimates.items()
        },
    }


def shirt_metrics(surface):
    data = {}
    for mode in (*MODES, "compensated", "combined"):
        trials = []
        for name, seed in cases(False):
            if seed % 100 >= 4:
                continue
            case = replace(make_case(seed, name), surface=surface)
            simulator = simulate if mode in MODES else simulate_arm
            rows, _, _, axial = simulator(case, mode)
            trials.append(score(rows, axial))
        data[mode] = metrics(trials)
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "run", type=Path, help="Private seated simulation directory with RobotCam EXR output"
    )
    parser.add_argument("surface", type=Path, help="Private 11x11 height field")
    args = parser.parse_args()
    report = {
        "mujoco": mj.__version__,
        "render": rendered_motion(args.run),
        "patch_n": 16,
        "pixels": {"rim": PIXELS[RIM].tolist(), "center": PIXELS[CORE].tolist()},
        "patch": shirt_metrics(np.load(args.surface)),
    }
    print(json.dumps(report, indent=2, allow_nan=False))
