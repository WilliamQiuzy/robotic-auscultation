"""Verify depth, timing, dynamics isolation and paired accounting on small fixtures."""

from dataclasses import replace

import mujoco as mj
import numpy as np
import pytest

from demo.contact.depth import (
    CORE,
    GRID,
    ORIGIN,
    RAYS,
    DepthStream,
    Noise,
    Registration,
)
from demo.contact.experiment import cases, paired, validate
from demo.contact.simulate import TARGET, model_xml
from demo.contact.trial import (
    GAIN,
    HANDOFF,
    Controller,
    make_case,
    score,
    shared_ik,
    simulate,
)


def plane(dx):
    return (TARGET[0] + dx - ORIGIN[0]) / RAYS[:, 0]


def test_first_hits_and_delivery_clock():
    model = mj.MjModel.from_xml_string(model_xml(camera_head=True))
    data = mj.MjData(model)
    data.qpos[:7] = shared_ik()(-0.155)
    data.mocap_pos[0] = TARGET + [0.003, 0, 0]
    mj.mj_forward(model, data)
    camera = DepthStream(12, Noise(0, 0, 120, blackout=(40, 80)))
    camera.capture(model, data, 0)
    camera.capture(model, data, 40)
    assert camera.poll(119) is None
    np.testing.assert_allclose(camera.poll(120), plane(0.003), atol=1e-8)
    assert camera.poll(120) is None
    assert camera.poll(160) is None
    data.qpos[:7] = shared_ik()(-0.012)
    mj.mj_forward(model, data)
    camera.capture(model, data, 80)
    assert camera.blocked == [False, False, True]
    assert camera.poll(200)[len(GRID) // 2] < plane(0.003)[len(GRID) // 2]


def test_foreground_can_change_the_center_without_moving_the_rim():
    z = plane(0.005)
    z[CORE] = plane(-0.012)[CORE]
    for method, expected in (("rim", 0.005), ("center", -0.012), ("frozen", 0.001)):
        estimate = Registration(method)
        for _ in range(9):
            estimate.update(plane(0.001))
        estimate.update(z)
        assert estimate.estimate == pytest.approx(expected, abs=1e-9)
        estimate.update(np.full(len(GRID), np.nan))
        assert estimate.estimate == pytest.approx(expected, abs=1e-9)


def test_vision_is_causal_and_has_a_handoff():
    a, b = (Controller("rim", GAIN, HANDOFF) for _ in range(2))
    for tick in range(HANDOFF + 100):
        before = plane(0.003) if tick % 40 == 0 else None
        after = plane(-0.003) if tick % 40 == 0 and tick >= HANDOFF else before
        assert a.step(tick, 0, 0, before) == b.step(tick, 0, 0, after)
    assert a.visual == pytest.approx(0.003, abs=1e-7)
    assert np.max(np.abs(np.diff(a.trace[:HANDOFF, 1]))) <= 0.00003001


def test_camera_loss_is_identical_to_tactile_control():
    case = make_case(1101, "delayed")
    dark = replace(case, noise=replace(case.noise, blackout=(0, 10000)))
    a, _, _, axial = simulate(case, "spring")
    b, _, camera, blind = simulate(dark, "rim")
    np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(axial, blind)
    assert len(camera.blocked) == 250
    assert np.all(np.abs(axial) <= a[:, 1] + 1e-8)
    assert np.mean(axial[3550:6650]) == pytest.approx(4, abs=0.05)
    actual = score(a, axial)
    assert actual["touch_ms"] == np.flatnonzero(a[:, 1] > 0.05)[0] - 2650
    assert actual["hold_n"] == pytest.approx(np.abs(a[3550:6650, 1] - 4).mean())


def test_fixed_splits_pairing_and_units():
    assert len(set(cases(False))) == 128 and len(set(cases(True))) == 16
    assert not set(cases(True)).intersection(cases(False))
    with pytest.raises(ValueError, match="Missing"):
        validate([], False)

    def row(t):
        return {"touch_ms": t, "regime": "standard"}

    result = paired([row(-22), row(12)], [row(15), row(-5)], "touch_ms")
    assert result == {"n": 2, "wins": 2, "ties": 0, "interval": [7.0, 7.0], "reduction": 7.0}


def test_damping_filter_reconstructs_unmodified_force_reference():
    from demo.contact.damping import DampedController
    from demo.contact.trial import FORCE_GOAL, REFERENCE

    controller = DampedController("spring", 18)
    for i, nominal in enumerate(REFERENCE):
        previous = controller.compression
        controller.step(i, nominal, 0, None)
        s = controller.compression
        assert abs(500 * s + 18000 * (s - previous) - FORCE_GOAL[i]) < 1e-10


def test_zero_damping_reuses_the_identical_baseline():
    from demo.contact.damping import simulate_arm

    case = make_case(1203, "delayed")
    expected, *_ = simulate(case, "rim")
    rows, *_ = simulate_arm(case, "rim")
    np.testing.assert_array_equal(rows, expected)


@pytest.mark.parametrize("file", ["evaluation", "replication", "damping", "damping-replication"])
def test_all_stored_intervals(file):
    import json

    from demo.contact import damping, experiment
    from demo.contact.simulate import ROOT

    bundle = json.loads((ROOT / "docs/data/contact" / (file + ".json")).read_text())
    analyze = damping.analyze if file.startswith("damping") else experiment.analyze
    report = analyze(bundle["trials"])
    assert report["criteria"] == bundle["summary"]["criteria"]
    for group, summary in report.items():
        if group in ("criteria", "passed"):
            continue
        for key, value in summary["effects"].items():
            expected = bundle["summary"][group]["effects"][key]
            if file.startswith("damping"):
                for metric, measure in value.items():
                    np.testing.assert_allclose(
                        measure["interval"], expected[metric]["interval"], atol=1e-10
                    )
            else:
                np.testing.assert_allclose(value["interval"], expected["interval"], atol=1e-10)
