"""Export a causal development trace for the same-ray study page."""

import argparse
import json
from pathlib import Path

import numpy as np

from .depth import FOOTPRINT, LENGTHS, ORIGIN, PIXELS, RAYS
from .probe_trials import DELAY, Measurements, TrialController, condition
from .ray_calibration import CalibratedRim, intersections
from .simulate import run
from .trial import make_case, shared_ik


class Recorder(Measurements):
    """Separate observer for annotations. No return labels go to the controller."""

    def __init__(self, case, field):
        super().__init__(case, field, "paired")
        self.observer = CalibratedRim("paired")
        self.frames = []

    def capture(self, model, data, tick):
        super().capture(model, data, tick)
        obs = self.pending.get(tick + DELAY)
        if obs is None:
            return
        view = self.observer
        view.update(obs)
        pairs = view.pairs
        predicted, _ = (
            intersections(view.pad.xpos, view.pad.xmat.reshape(3, 3))
            if view.surface.reference is not None
            else (np.full(len(RAYS), np.nan), None)
        )
        # Exact identity is used only to color the figure. 0 = missing, 1 =
        # surface, 2 = cylindrical wall, 3 = rear face, 4 = contact disk.
        pad = self.data.body("pad")
        xyz = ORIGIN + RAYS * (self.dist / LENGTHS)[:, None]
        local = (xyz - pad.xpos) @ pad.xmat.reshape(3, 3)
        labels = np.select(
            [~np.isfinite(obs.depth), self.hit == 0, self.hit == 1, local[:, 2] < -0.044999],
            [0, 1, 4, 3],
            default=2,
        )

        def mm(x):
            return [round(float(d) * 1000, 3) if np.isfinite(d) else None for d in x]

        self.frames.append(
            {
                "ms": tick,
                "labels": "".join(map(str, labels)),
                "z": mm(obs.depth),
                "residual": mm(obs.depth - predicted),
                "bias": mm(pairs.fit("paired")) if pairs.matches >= 6 else None,
                "matches": pairs.matches,
                "crossings": pairs.crossings,
                "radius": round(1000 * pairs.radius_delta, 3)
                if pairs.crossings >= 4 and pairs.matches >= 6
                else None,
            }
        )


def example():
    case = make_case(121300, "standard")
    field = condition("joint", case.seed)
    stream = Recorder(case, field)
    control = TrialController("paired")
    run(
        feedback=False,
        surface=case.surface,
        ik=shared_ik(),
        motion=case.motion,
        controller=control,
        camera=stream,
    )
    np.testing.assert_array_equal(stream.observer.pairs.count, control.vision.pairs.count)
    return {
        "seed": case.seed,
        "delay": DELAY,
        "pixels": PIXELS.tolist(),
        "disk": FOOTPRINT.tolist(),
        "truth": round(1000 * (field.radius - 0.032), 3),
        "bias": (field.bias * 1000).round(3).tolist(),
        "frames": stream.frames,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.parse_args().output.write_text(
        json.dumps(example(), separators=(",", ":"), allow_nan=False) + "\n"
    )
