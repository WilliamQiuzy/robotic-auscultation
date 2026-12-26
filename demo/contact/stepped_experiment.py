"""Secondary closed-loop challenge with a stepped housing and two unmodeled bushings."""

import argparse
import json
import platform
import xml.etree.ElementTree as ET
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mujoco as mj
import numpy as np
import scipy

from .depth import FOOTPRINT, RAYS
from .experiment import metrics
from .probe_experiment import timing_difference
from .probe_replay import LAYERS, stepped
from .probe_trials import Measurements, TrialController, condition
from .ray_calibration import CalibratedRim
from .simulate import TOOL, model_xml, run
from .trial import CLOCK, make_case, score, shared_ik

ARMS = ("released", "cylinder", "affine", "fixed", "cap", "paired")
GROUPS = ("joint", "transfer")


def stepped_scene(surface, delta):
    """Change visual geometry only. Neither bushing is in the estimator."""
    xml = ET.fromstring(model_xml(surface))
    pad = xml.find(".//body[@name='pad']")
    pad.remove(pad.find("geom"))

    def add(x, z, r, h):
        ET.SubElement(
            pad,
            "geom",
            type="cylinder",
            pos=f"{x} 0 {z - TOOL}",
            size=f"{r} {h / 2}",
            mass="0",
            contype="0",
            conaffinity="0",
        )

    for center, r, height in LAYERS:
        add(0, center, r + delta, height)
    for x in (-0.023, 0.023):
        add(x, 0.15, 0.006, 0.013)
    return mj.MjModel.from_xml_string(ET.tostring(xml, encoding="unicode"))


class SteppedRim(CalibratedRim):
    """Same residual fit with a union of nominal cylinders as reference."""

    def __init__(self, arm):
        super().__init__("paired" if arm == "cap" else arm)
        self.cap_only = arm == "cap"

    def update(self, observation):
        self.surface.update(observation.depth)
        if self.surface.reference is None:
            return
        self.data.qpos[:] = observation.joints
        mj.mj_kinematics(self.model, self.data)
        z, j = stepped(self.pad.xpos, self.pad.xmat.reshape(3, 3))
        if self.cap_only:
            z[j != 0] = np.nan
        self.pairs.observe(observation.depth, z, j)
        bias = self.pairs.fit(self.method)
        reference = self.surface.reference - bias * RAYS[:, 0]
        motion = self.surface.estimate - self.surface.anchor
        self.estimate = float(np.nanpercentile(reference[FOOTPRINT], 10) + motion)


def setup(case, field, arm):
    if arm not in ARMS:
        raise ValueError(arm)
    mode = "released" if arm == "released" else "paired"
    stream = Measurements(case, field, mode)
    stream.model = stepped_scene(case.surface, field.radius - 0.032)
    stream.data = mj.MjData(stream.model)
    controller = TrialController(mode)
    if arm not in ("released", "cylinder"):
        controller.vision = SteppedRim(arm)
    return controller, stream


def jobs():
    for index, group in enumerate(GROUPS):
        for i in range(40):
            for arm in ARMS:
                yield group, 133000 + 100 * index + i, arm


def evaluate(job):
    group, seed, arm = job
    case = make_case(seed, "standard")
    control, camera = setup(case, condition(group, seed), arm)
    axial = np.empty(len(CLOCK))
    rows = run(
        feedback=False,
        surface=case.surface,
        ik=shared_ik(),
        motion=case.motion,
        controller=control,
        camera=camera,
        axial=axial,
    )
    stats = score(rows, axial)
    if stats["touch_ms"] is None:
        stats["touch_ms"] = 7350
    stats.update(control.readout, group=group, seed=seed, arm=arm)
    return stats


def analyze(records):
    if [(r["group"], r["seed"], r["arm"]) for r in records] != list(jobs()):
        raise ValueError("Unpaired stepped experiment")
    result = {}
    draws = np.random.default_rng(681).integers(40, size=(20000, 40))
    for group in GROUPS:
        rows = {a: [r for r in records if r["group"] == group and r["arm"] == a] for a in ARMS}
        result[group] = {
            "metrics": {a: metrics(rows[a]) for a in ARMS},
            "effects": {
                a: timing_difference(rows[a], rows["paired"], draws) for a in ARMS if a != "paired"
            },
        }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.verify:
        data = json.loads(args.output.read_text())
        if data["summary"] != analyze(data["trials"]):
            raise ValueError("Summary mismatch")
        print("Verified", len(data["trials"]), "trial records")
    else:
        if args.output.exists():
            parser.error("Use a fresh path or --verify")
        with ProcessPoolExecutor(args.workers) as pool:
            records = list(pool.map(evaluate, jobs()))
        bundle = {
            "environment": {
                "python": platform.python_version(),
                "machine": platform.machine(),
                "numpy": np.__version__,
                "scipy": scipy.__version__,
                "mujoco": mj.__version__,
            },
            "trials": records,
            "summary": analyze(records),
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x") as f:
            f.write(json.dumps(bundle, allow_nan=False, separators=(",", ":")) + "\n")
