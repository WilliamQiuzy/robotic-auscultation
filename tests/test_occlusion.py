"""Measurement contracts without any of the external camera archives."""

from types import SimpleNamespace

import numpy as np
import pytest

from demo.contact.depth import ORIGIN, RAYS
from demo.contact.probe_trials import Condition
from demo.contact.ray_calibration import Observation, intersections
from demo.occlusion.observer import (
    AXIS,
    Guidance,
    N,
    Observer,
    Record,
    ToolTrack,
    corrected_patch,
    shadow,
)
from demo.occlusion.schedule import Site
from demo.occlusion.trials import execute


def test_tool_offset_does_not_gate_large_valid_returns():
    estimator = ToolTrack()
    radius = 0.0011
    bias = np.linspace(-0.08, 0.075, N)
    z = np.full(N, 0.4)
    for cycle in range(4):
        jac = np.zeros(N) if cycle % 2 == 0 else np.full(N, -1.9)
        reading = z + bias + radius * jac
        reading[0] = np.nan
        estimator.push(reading, z, jac)
    assert np.isnan(estimator.bias[0])
    assert estimator.crossings == N - 1
    assert estimator.radius == pytest.approx(radius)
    np.testing.assert_allclose(estimator.bias[1:], (bias * AXIS)[1:], atol=1e-13)


def test_occlusion_mask_covers_the_accepted_interior():
    from scipy.spatial.transform import Rotation

    rotation = Rotation.from_euler("y", np.pi / 2).as_matrix()
    total = 0
    for depth in (0.34, 0.41, 0.46, 0.49):
        position = ORIGIN + depth * RAYS[N // 2]
        predicted, _ = intersections(position, rotation)
        keep = np.isfinite(predicted)
        assert np.all(shadow(position, rotation)[keep])
        total += keep.sum()
    assert total > 100


def test_ray_correspondence_cancels_shared_drift_but_exposes_material_change():
    initial = np.linspace(-0.02, 0.05, N)
    tool = np.sin(np.arange(N)) * 0.018
    translation = 0.004
    prior = Record(initial + 0.006, tool, -0.002, 0.004, 2.6)
    drift = np.linspace(-0.006, 0.008, N)
    surface = initial + translation + drift
    cur = tool + drift
    np.testing.assert_allclose(corrected_patch(surface, cur, prior, "matched"), translation)
    np.testing.assert_allclose(
        corrected_patch(surface + 0.003, cur, prior, "matched"), translation + 0.003
    )
    np.testing.assert_allclose(corrected_patch(surface, cur, prior, "stored"), translation + drift)
    assert np.mean(abs(corrected_patch(surface, cur, prior, "reversed") - translation)) > 0.01
    with pytest.raises(ValueError):
        corrected_patch(surface, cur, prior, "oracle")


def test_no_absolute_reference_from_test_slide():
    o = Observer()
    sample = Observation(np.full(N, 0.51), np.r_[np.zeros(7), 0.001])
    for _ in range(75):
        o.update(sample)
    assert o.record is None
    g = Guidance("matched")
    for _ in range(75):
        g.update(sample)
    assert g.used == 0 and g.estimate == 0


def test_anchor_freezes_and_does_not_read_future_probe_returns():
    prior = Record(np.full(N, 0.02), np.full(N, 0.012), 0.0, 0.0, 2.6)
    g = Guidance("matched", prior)
    obs = SimpleNamespace(
        initial=np.full(N, 0.024),
        tracker=SimpleNamespace(bias=np.full(N, 0.014), crossings=4),
        time=2.08,
        motion=lambda: 0.0,
        update=lambda _: None,
    )
    g.obs = obs
    g.update(None)
    assert g.estimate == pytest.approx(0.002 + g.TRIM)
    obs.time += 0.04
    obs.tracker.bias[:] = -0.2
    obs.initial[:] = 0.0
    g.update(None)
    assert g.estimate == pytest.approx(0.002 + g.TRIM)
    obs.motion = lambda: 0.0005
    g.update(None)
    assert g.estimate == pytest.approx(0.0025 + g.TRIM)


def test_injection_changes_exactly_the_intended_surfaces():
    original = Condition(np.linspace(-0.01, 0.02, N), 0.031, np.linspace(0.01, 0.06, N), False)
    site = Site("S5", 0, 0, 50, 50, 1500, 1100, original, True)
    _, drift = site.case("drift")
    _, changed = site.case("changed")
    np.testing.assert_allclose(drift.difference, original.difference)
    assert np.std(drift.bias - original.bias) > 0.0005
    np.testing.assert_allclose(changed.bias + changed.difference, original.bias + original.difference)
    np.testing.assert_allclose(abs(changed.bias - original.bias), 0.004)


def test_closed_loop_estimate_uses_real_frames_before_contact():
    field = Condition(np.linspace(0.025, 0.048, N), 0.031, np.linspace(0.002, 0.018, N), False)
    cal, prior = execute(411001, "standard", field, "calibration")
    assert cal["ready"] and cal["visual_mm"] == 0.0
    matched = execute(411002, "standard", field, "matched", prior)
    assert matched["locked"] and matched["pre_touch"] and matched["matches"] >= 8
    assert matched["visual_mm"] > 0.1 and matched["mask"]["tool_correct"] > 200
    assert matched["bias"]["corrected_error_mm"] < 5
    zero = execute(411002, "standard", field, "matched")
    spring = execute(411002, "standard", field, "spring")
    assert not zero["locked"] and zero["visual_mm"] == 0.0
    assert zero["touch_ms"] == spring["touch_ms"]


def test_translation_preserves_probe_coordinates_and_masks_unseen_borders():
    from demo.occlusion.alignment import RANGE_TO_X, align

    rng = np.random.default_rng(888)
    image = rng.normal(0, 0.015, (17, 17))
    before = image[1:12, 6:17].ravel() * RANGE_TO_X
    now = image[3:14, 3:14].ravel() * RANGE_TO_X
    tool = rng.normal(0, 0.020, 121)
    r = Record(before, tool, 0.0, 0.0, 2.6)
    result, estimated = align(now + 0.004, r)
    assert estimated == (-2, 3)
    assert result.tool is tool
    keep = np.isfinite(result.surface_error)
    assert keep.sum() == 72
    np.testing.assert_allclose(result.surface_error[keep], now[keep])
    same, estimated = align(before, r)
    assert same is r and estimated == (0, 0)


def test_flat_or_missing_pattern_cannot_establish_correspondence():
    from demo.occlusion.alignment import align

    flat = np.zeros(121)
    missing = np.full(121, np.nan)
    r = Record(flat, flat, 0.0, 0.0, 2.6)
    assert align(flat, r) == (None, None)
    assert align(missing, r) == (None, None)
