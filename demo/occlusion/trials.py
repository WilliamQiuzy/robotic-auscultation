"""Run the existing controller unchanged except for its visual input."""

from dataclasses import dataclass

import numpy as np

from demo.contact.depth import FOOTPRINT
from demo.contact.probe_trials import DELAY, Measurements, TrialController
from demo.contact.simulate import HZ, run
from demo.contact.trial import CLOCK, HANDOFF, make_case, score, shared_ik

from .alignment import RegisteredGuidance
from .observer import AXIS, Guidance, Observer


class InstrumentedCamera(Measurements):
    """Ground truth stays here for scoring and never enters a delivered observation."""

    def __init__(self, case, field):
        super().__init__(case, field, "paired")
        self.truth = []

    def capture(self, model, data, tick):
        super().capture(model, data, tick)
        if tick + DELAY in self.pending:
            self.truth.append(self.hit.copy())


@dataclass
class Masks:
    frame: float
    tool: np.ndarray
    clear: np.ndarray


class CaptureLog:
    """Record predictions from the estimator. The control loop sees only estimate."""

    def __init__(self, mode, prior):
        if mode == "registered":
            self.guidance = RegisteredGuidance(prior)
        else:
            self.guidance = Guidance(mode, prior) if mode != "calibration" else None
        self.obs = self.guidance.obs if self.guidance else Observer(calibrating=True)
        self.estimate = 0.0
        self.masks = []
        self.radius = None
        self.tool_bias = None

    def update(self, observation):
        if self.guidance:
            self.guidance.update(observation)
            self.estimate = self.guidance.estimate
        else:
            self.obs.update(observation)
        if self.obs.time <= Guidance.FREEZE:
            self.masks.append(Masks(self.obs.time, self.obs.tool_seen.copy(), self.obs.visible.copy()))
            self.radius = self.obs.tracker.radius
            self.tool_bias = self.obs.tracker.bias.copy()


def mask_metrics(log, cam):
    """Only score after the trajectory is complete."""
    truth = np.stack(cam.truth[: len(log.masks)])
    tool = np.stack([m.tool for m in log.masks])
    clear = np.stack([m.clear for m in log.masks])
    return {
        "hits": int((truth > 0).sum()),
        "tool": int(tool.sum()),
        "tool_correct": int((tool & (truth > 0)).sum()),
        "clear": int(clear.sum()),
        "clear_correct": int((clear & (truth == 0)).sum()),
        "footprint_pairs": int((FOOTPRINT & clear[:9].any(axis=0) & (tool.sum(axis=0) >= 3)).sum()),
        "radius_error_mm": 1000 * abs(log.radius - (cam.field.radius - 0.032)),
    }


def bias_metrics(log, field, prior):
    """Use injected errors only after rollout, on the same rays for every comparison."""
    if prior is None:
        return None
    valid = (
        FOOTPRINT
        & np.isfinite(log.tool_bias)
        & np.isfinite(prior.contrast)
        & np.isfinite(log.obs.initial)
    )
    if not valid.any():
        return None
    target = field.bias * AXIS
    differential = -field.difference * AXIS

    def mae(error):
        return 1000 * float(np.mean(np.abs(error[valid])))

    return {
        "count": int(valid.sum()),
        "target_mm": mae(target),
        "contrast_mm": mae(differential),
        "contrast_error_mm": mae(prior.contrast - differential),
        "tool_error_mm": mae(log.tool_bias - target + differential),
        "stored_error_mm": mae(prior.surface_error - target),
        "corrected_error_mm": mae(log.tool_bias + prior.contrast - target),
    }


def execute(seed, regime, field, mode, prior=None):
    case = make_case(seed, regime)
    control = TrialController("spring" if mode in ("spring", "calibration") else "paired")
    log = None
    camera = None
    if mode != "spring":
        log = CaptureLog(mode, prior)
        control.vision = log
        camera = InstrumentedCamera(case, field)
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
    outcome = score(rows, axial)
    touch = outcome["touch_ms"]
    if touch is None:
        outcome["touch_ms"] = 7350
    first = 2650 + outcome["touch_ms"]
    visual = control.trace[: min(first, HANDOFF), 0]
    outcome.update(
        seed=seed,
        arm=mode,
        visual_mm=1000 * float(np.max(np.abs(visual), initial=0.0)),
        near_limit=bool(np.any(abs(control.trace[:HANDOFF, 0]) > 0.0109)),
        shift_2250_mm=1000 * float(control.trace[2250, 0]),
    )
    if mode == "calibration":
        record = log.obs.record
        outcome.update(ready=record is not None, exposure=record.exposure if record else None)
        return outcome, record
    if mode in ("matched", "registered"):
        guidance = log.guidance
        if mode == "registered":
            outcome["predicted"] = list(guidance.offset) if guidance.offset is not None else None
            prior = guidance.prior
        outcome["mask"] = mask_metrics(log, camera)
        outcome["bias"] = bias_metrics(log, field, prior)
        ready = guidance.freeze is not None
        outcome.update(
            locked=ready,
            matches=guidance.n,
            crossings=guidance.crossings,
            exposure=guidance.freeze,
            updates=guidance.used,
            pre_touch=bool(ready and round(HZ * guidance.freeze) + DELAY < first),
            spread_mm=1000 * guidance.scatter if guidance.scatter is not None else None,
        )
    return outcome
