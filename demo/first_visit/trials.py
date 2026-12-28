"""Controller comparisons. All reference scores are computed after the rollout."""

import numpy as np

from demo.contact.depth import FOOTPRINT, PERIOD
from demo.contact.probe_trials import DELAY, TrialController
from demo.contact.simulate import run
from demo.contact.trial import CLOCK, HANDOFF, make_case, score, shared_ik
from demo.occlusion.observer import AXIS, Guidance
from demo.occlusion.trials import execute

from .control import FirstVisit
from .guard import GuardedController
from .plan import BLIND, FOLLOWUP, OLD, inputs
from .rig import CAP
from .sensor import StripeCamera


def simulate(
    seed,
    regime,
    field,
    mode="live",
    *,
    prior=None,
    jitter=0.00035,
    ramp=0.0,
    loss=False,
    trace=False,
    window=(1000, 1800),
):
    case = make_case(seed, regime)
    control = GuardedController() if mode == "guarded" else TrialController("paired")
    legacy = mode in ("stored", "matched", "phase")
    if legacy:
        guide = Guidance(mode, prior)
    else:
        if prior is not None:
            raise ValueError("First-visit methods cannot use a previous touch")
        guide = (
            control.vision
            if mode == "guarded"
            else FirstVisit("live" if mode == "dark" else mode)
        )
    control.vision = guide
    camera = StripeCamera(
        case,
        field,
        jitter=jitter,
        ramp=ramp,
        loss=loss,
        dark=legacy or mode == "dark",
        window=window,
    )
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
    result = score(rows, axial)
    if result["touch_ms"] is None:
        result["touch_ms"] = 7350
    touch = 2650 + result["touch_ms"]
    result.update(
        seed=seed,
        arm=mode,
        near_limit=bool(np.any(abs(control.trace[:HANDOFF, 0]) > 0.0109)),
        visual_mm=1000
        * float(np.max(abs(control.trace[: min(touch, HANDOFF), 0]), initial=0)),
    )
    if mode == "guarded":
        result["handoff_ms"] = control.handoff
    if not legacy:
        times = np.arange(len(guide.shifts)) * PERIOD + CAP.stop * PERIOD
        usable = times + DELAY < min(2300, touch)
        start = guide.first * PERIOD + DELAY if guide.first is not None else None
        result.update(
            start_ms=start,
            ready=bool(start is not None and start < touch),
            points=guide.points,
            cap=len(guide.angles),
            correction_mm=1200 * guide.angle,
            changed=guide.changed,
            rim_count=guide.rim_count,
            fit_error_mm=1000 * camera.plane_error,
        )
        if guide.offset is not None:
            use = FOOTPRINT & np.isfinite(guide.offset)

            def change(t):
                return ramp * np.clip((t - window[0]) / (window[1] - window[0]), 0, 1)

            initial = np.asarray(guide.obs.first)
            reference_shift = np.nanmean(
                np.where(
                    np.isfinite(initial), change(np.arange(9) * PERIOD)[:, None], np.nan
                ),
                axis=0,
            )
            true = (field.bias + reference_shift) * AXIS
            if use.any():
                result.update(
                    raw_mm=1000 * float(np.mean(abs(true[use]))),
                    residual_mm=1000
                    * float(np.mean(abs(guide.offset[use] - true[use]))),
                )
            result["anchor_mm"] = 1000 * guide.anchor
            if usable.any():
                estimate = float(np.asarray(guide.shifts)[usable][-1])
                expected = np.median(
                    AXIS * (change(times[usable][-1]) - reference_shift)
                )
                result.update(
                    drift_mm=1000 * estimate,
                    drift_error_mm=1000 * float(abs(estimate - expected)),
                )
    if trace:
        return result, guide, control.trace, rows
    return result


def run_site(job):
    site, stage, old = job
    if stage in ("confirmation", "followup"):
        groups = BLIND if stage == "confirmation" else FOLLOWUP
    else:
        groups = {name: OLD[name] for name in old["groups"]}
    # Only the old controls get an independent spring visit.
    calibration, prior = execute(site.prior_seed, "standard", site.field, "calibration")
    if not calibration["ready"]:
        raise ValueError("Prior unavailable for a historical control")
    if old is not None and calibration != old["calibration"]:
        raise ValueError("Historical calibration changed")
    trials = {}
    cached = {}
    for group, arms in groups.items():
        seed, regime, field, options = inputs(site, group)
        compare = "clean" if group == "mount" else group
        entries = {}
        for mode in arms:
            key = (seed, mode, "spring" if mode == "spring" else compare)
            legacy = mode in ("spring", "matched", "stored", "phase")
            if key in cached and legacy:
                row = cached[key]
            elif mode == "spring":
                row = execute(seed, regime, field, "spring")
            else:
                record = prior if mode in ("stored", "matched") else None
                row = simulate(seed, regime, field, mode, prior=record, **options)
            if legacy:
                cached[key] = row
            if old and mode in old["groups"][group] and legacy:
                ref = old["groups"][group][mode]
                for metric in (
                    "seed",
                    "touch_ms",
                    "loss_ms",
                    "mae_n",
                    "axial_peak_n",
                    "visual_mm",
                ):
                    if not np.isclose(row[metric], ref[metric], rtol=0, atol=1e-8):
                        raise ValueError(f"Historical {mode} {metric} changed")
            entries[mode] = row
        trials[group] = entries
    return {
        "source": site.source,
        "scene": site.scene,
        "site": site.site,
        "row": site.row,
        "col": site.col,
        "prior": calibration,
        "groups": trials,
    }
