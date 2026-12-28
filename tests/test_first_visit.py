"""First-visit geometry, causal visibility, drift and control contracts."""

from dataclasses import fields
from types import SimpleNamespace

import numpy as np
import pytest

from demo.contact.depth import CALIBRATION, ORIGIN
from demo.contact.probe_trials import Condition
from demo.contact.simulate import TARGET
from demo.first_visit.control import FirstVisit, predict, profile, visible
from demo.first_visit.geometry import extract, points, reference_angle
from demo.first_visit.rig import CAP, COLUMNS, LIGHT, SWEEP, Packet, program
from demo.first_visit.sensor import blocked
from demo.first_visit.trials import simulate


def stripe(frame, position, err=0.0):
    # Independent pinhole projection onto a plane normal to the approach axis.
    x = position
    angle, rows = program(frame)
    z = LIGHT[2] + (x - LIGHT[0]) * np.tan(angle + err)
    centers = np.vstack(
        [np.full(101, x), np.linspace(-0.06, 0.06, 101), np.full(101, z)]
    ).T
    uv = CALIBRATION.project(centers + TARGET)[0]
    v = np.interp(COLUMNS, uv[::-1, 0], uv[::-1, 1])
    return (12 + 200 * np.exp(-0.5 * ((rows[:, None] - v) / 0.9) ** 2)).astype(np.uint8)


def test_image_measurement_units_and_missing_columns():
    assert [v.name for v in fields(Packet)] == ["depth", "joints", "image", "frame"]
    for x in [-0.005, 0.002, 0.006]:
        image = stripe(0, x)
        image[:, ::3] = 0
        p = points(0, image)
        assert len(p) >= 15
        assert np.max(abs(p[:, 0] - x)) < 0.00006
    empty = np.zeros((37, 27), np.uint8)
    empty[18] = 255
    assert not len(extract(0, empty))
    assert not len(points(0, None))


def test_cap_recovers_signed_rotation_without_target():
    # Cap is 45 mm behind the encoder tip.
    from demo.contact.depth import PERIOD
    from demo.contact.trial import REFERENCE

    i = CAP.start + 3
    x = REFERENCE[PERIOD * i]
    rot = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    obs = SimpleNamespace(pad=SimpleNamespace(xpos=TARGET + [x, 0, 0], xmat=rot))
    for angle in [-0.0012, 0.0009]:
        photo = stripe(i, x - 0.045, angle)
        assert reference_angle(i, photo, obs) == pytest.approx(angle, abs=5e-5)
    assert reference_angle(i, None, obs) is None


def test_temporal_sweep_separates_motion_and_tilt():
    pts = []
    for i, z in enumerate(SWEEP):
        y = np.linspace(-0.028, 0.028, 21)
        t = (i - 4) / 6
        m = 0.0015 * t + 0.00027 * (t * t - 20 / 108)
        x = 0.004 + m + 0.07 * y - 0.033 * z + 1.15 * y * y + 0.83 * z * z
        pts.append(np.column_stack([x, y, np.full(len(x), z)]))
    np.testing.assert_allclose(
        profile(pts),
        [0.004, 0.0021, -0.00099, 1.15 * 0.0009, 0.83 * 0.0009, 0],
        atol=1e-10,
    )
    assert profile(pts[:5]) is None
    assert profile([pts[0]] * 13) is None


def test_pose_and_light_shadows_do_not_require_hit_ids():
    xyz = np.array([[0.0, 0.0, 0.0], [0.0, 0.2, 0.2]])
    assert blocked(
        xyz, np.array([0.0, 0.0, 0.5]), np.array([0.0, 0.0, 0.27]), np.eye(3), 0.032
    ).tolist() == [True, False]
    obs = SimpleNamespace(
        pad=SimpleNamespace(xpos=(ORIGIN + TARGET) / 2, xmat=np.eye(3))
    )
    assert np.array_equal(visible(xyz, obs), xyz[1:])


def test_target_drift_is_estimated_only_after_observations():
    f = FirstVisit()
    for t in np.arange(10) * 0.00012:
        assert f.fuse(t, t) == pytest.approx(t)
    assert f.bias == 0 and not f.changed
    assert f.fuse(0.005, 0.001) == pytest.approx(0.001)
    assert f.bias == 0
    assert f.fuse(0.005, 0.001) == pytest.approx(0.001)
    assert f.changed and f.bias == pytest.approx(0.004)
    assert f.fuse(0.005, np.nan) == pytest.approx(0.001)
    assert np.isnan(f.fuse(np.nan, np.nan))
    assert predict([np.nan] * 10) is None
    assert predict(np.arange(10) * 0.00008) == pytest.approx(0.00072 + 0.002 * 0.214)


def test_prior_is_not_an_input_and_time_cannot_jump():
    with pytest.raises(ValueError, match="regular"):
        FirstVisit().update(Packet(np.zeros(121), np.zeros(8), None, 1))
    with pytest.raises(ValueError, match="previous"):
        simulate(59161, "standard", None, prior=object())
    with pytest.raises(ValueError):
        FirstVisit("oracle")


def test_closed_loop_first_contact_and_dark_fallback():
    from demo.occlusion.trials import execute

    field = Condition(
        np.linspace(0.02, 0.06, 121), 0.031, np.linspace(-0.02, 0.02, 121), False
    )
    baseline = execute(71002, "standard", field, "spring")
    dark = simulate(71002, "standard", field, "dark")
    assert not dark["ready"] and dark["visual_mm"] == 0
    assert all(
        dark[k] == baseline[k] for k in ("touch_ms", "loss_ms", "mae_n", "axial_peak_n")
    )
    run, guide, cmd, rows = simulate(71002, "standard", field, ramp=0.004, trace=True)
    assert run["ready"] and run["changed"] and run["cap"] >= 4
    assert 1880 <= run["start_ms"] < 2650 + run["touch_ms"]
    assert np.all(cmd[:1880, 0] == 0)
    assert abs(cmd[2160, 0]) > 0.0001
    assert np.all(rows[:1880, 1] == 0)
    assert run["residual_mm"] < 1
    assert run["drift_error_mm"] < 1
    assert guide.anchor is not None


def test_future_perturbations_leave_the_prior_command_prefix_identical():
    field = Condition(np.full(121, 0.035), 0.033, np.full(121, -0.01), False)
    traces = [
        simulate(82031, "shifted", field, ramp=v, window=(2080, 2160), trace=True)[2]
        for v in (-0.004, 0.004)
    ]
    # First nonzero perturbation at exposure 2120 reaches the controller at 2200.
    np.testing.assert_array_equal(traces[0][:2200], traces[1][:2200])


def test_guard_holds_last_witnessed_estimate(monkeypatch):
    from demo.first_visit.guard import GuardedController

    c = GuardedController()

    def observe(self, sample):
        self.optical.append(sample)
        self.first = 48
        self.estimate = len(self.optical) * 0.001

    monkeypatch.setattr(FirstVisit, "update", observe)
    v = c.vision
    for x in [np.nan, 1, np.nan, 1]:
        v.update(x)
        assert v.first is None and v.estimate == 0.0
    v.update(1)
    assert v.estimate == 0.005
    for _ in range(6):
        v.update(np.nan)
    assert v.estimate == 0.006
    c.step(2620, 0.0, 0.00010, None)
    cmd = c.visual
    assert cmd > 0
    c.step(2621, 0.0, 0.00016, None)
    c.step(2622, 0.001, 0.00001, None)
    assert c.handoff == 2621 and c.visual == cmd
    assert c.trace[2622, 1] > c.trace[2621, 1]


def test_guard_cannot_read_prior_and_abstains_without_rim():
    from demo.occlusion.trials import execute

    field = Condition(np.full(121, 0.018), 0.033, np.full(121, -0.012), False)
    with pytest.raises(ValueError, match="previous"):
        simulate(82034, "shifted", field, "guarded", prior=object())
    ref = execute(82034, "shifted", field, "spring")
    v = simulate(82034, "shifted", field, "guarded", loss=True, ramp=-0.005)
    assert not v["ready"] and not v["rim_count"] and v["cap"] >= 4
    assert all(v[k] == ref[k] for k in ("touch_ms", "mae_n", "loss_ms", "axial_peak_n"))
