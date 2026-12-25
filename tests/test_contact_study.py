"""Numerical checks on an analytic fixture. No downloaded person, CAD or GPU required."""

import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np
import pytest

from demo.contact.produce import RATE, synthesize, telemetry
from demo.contact.robotcam import HEIGHT, WIDTH, RobotCam, validate_depth
from demo.contact.simulate import (
    DURATION,
    GOAL_N,
    HOLD,
    HZ,
    TARGET,
    URDF,
    model_xml,
    run,
)


@pytest.fixture(scope="module")
def surface():
    y, z = np.meshgrid(*([np.linspace(-0.045, 0.045, 11)] * 2))
    # Deliberately asymmetric so a vertical flip is observable.
    return 2.0 * y**2 + 3.0 * z**2 + 0.016 * z + 0.001


@pytest.fixture(scope="module")
def pair(surface):
    return run(surface=surface), run(surface=surface, feedback=False)


def test_contact_field_in_world_coordinates(surface):
    m = mj.MjModel.from_xml_string(model_xml(surface))
    d = mj.MjData(m)
    d.mocap_pos[0] = TARGET
    mj.mj_forward(m, d)
    geom = d.geom(0)
    size = m.hfield_size[0]
    for i, j in [(0, 8), (4, 9), (9, 2), (5, 5)]:
        height = m.hfield_data.reshape(11, 11)[10 - i, j] * size[2]
        p = geom.xpos + geom.xmat.reshape(3, 3) @ [
            (j - 5) * 0.009,
            (5 - i) * 0.009,
            height,
        ]
        assert np.allclose(p - TARGET, [surface[i, j], (j - 5) * 0.009, (i - 5) * 0.009], atol=1e-8)


def test_full_cycle_and_joint_limits(pair):
    robot = ET.parse(URDF)
    for a in pair:
        assert a.shape == (DURATION * HZ, 14)
        assert np.isfinite(a).all()
        assert np.allclose(a[:, 0], np.arange(len(a)) / HZ)
        assert np.max(np.linalg.norm(a[:, 5:7] - TARGET[1:], axis=1)) < 0.002
        assert a[0, 4] < TARGET[0] - 0.14 and a[-1, 4] < TARGET[0] - 0.14
        assert not np.any(a[:2000, 1]) and not np.any(a[-2000:, 1])
        assert a[:, 1].min() >= 0 and a[:, 2].max() < 0.011
        for i in range(1, 8):
            lim = robot.find(f"joint[@name='openarm_left_joint{i}']/limit")
            q = a[:, i + 6]
            assert q.min() >= float(lim.get("lower"))
            assert q.max() <= float(lim.get("upper"))
            assert abs(np.diff(q)).max() * HZ <= float(lim.get("velocity"))


def test_paired_hold_and_feedback(pair):
    controlled, baseline = pair
    assert np.array_equal(controlled[:, [0, 3]], baseline[:, [0, 3]])
    assert np.array_equal(controlled[:3150], baseline[:3150])
    hold = slice(*(round(t * HZ) for t in HOLD))
    force = controlled[hold, 1]
    assert np.min(force) > 3
    assert np.mean(abs(force - GOAL_N)) < 0.2
    assert np.mean(abs(force - GOAL_N)) < np.mean(abs(baseline[hold, 1] - GOAL_N))
    assert abs(force.mean() - 500 * controlled[hold, 2].mean()) < 0.05


def test_audio_and_display_clock(pair):
    a, baseline = pair
    audio = synthesize(a)
    assert audio.shape == (RATE * DURATION, 2)
    assert 0.5 < abs(audio).max() < 0.9
    assert abs(audio[0]).max() == 0
    trace = telemetry(a, baseline, audio)
    assert len(trace["audio_rms"]) == len(trace["force_n"]) == DURATION * trace["hz"]
    touch = np.flatnonzero(a[:, 1] > 0.05)
    assert trace["touch_s"] == touch[0] / HZ
    assert trace["release_s"] == touch[-1] / HZ
    assert trace["force_n"][500] == pytest.approx(a[5 * HZ, 1], abs=0.00051)
    assert trace["audio_rms"][500] == pytest.approx(
        np.mean(audio[RATE * 5 : RATE * 5 + 480] ** 2) ** 0.5, abs=0.00006
    )


@pytest.mark.parametrize("bad", [np.zeros((11, 11)), np.full((11, 11), np.nan), np.eye(8)])
def test_reject_invalid_patch(bad):
    with pytest.raises(ValueError, match="Invalid contact patch"):
        model_xml(bad)


def test_camera_registration_and_projection():
    camera = RobotCam.for_study()
    uv, z = camera.project(TARGET)
    # Archived L3 framing at 1920 x 1080, scaled to the render.
    np.testing.assert_allclose(uv, np.array([833.647989, 592.188546]) / 3, atol=1e-5)
    assert z == pytest.approx(0.501920186)
    pose = camera.world_from_optical
    np.testing.assert_allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=1e-6)
    assert np.linalg.det(pose[:3, :3]) == pytest.approx(1)
    np.testing.assert_allclose(camera.world_from_camera[:, 2], -pose[:, 2])
    pixels = np.array([[0.5, 0.5], [320.0, 180.0], [601.5, 290.5]])
    zs = np.array([0.22, 0.5, 0.9])
    xyz = np.column_stack((camera.rays(pixels), np.ones(len(zs)))) * zs[:, None]
    projected, depths = camera.project(xyz @ pose[:3, :3].T + pose[:3, 3])
    np.testing.assert_allclose(pixels, projected, atol=1e-5)
    np.testing.assert_allclose(zs, depths)
    with pytest.raises(ValueError, match="in front"):
        camera.project(pose[:3, 3] - pose[:3, 2])


def test_optical_depth_and_measurement_guards():
    # A flat fronto-parallel surface has constant Z even at the corners.
    depth = np.full((HEIGHT, WIDTH), 0.5, dtype=np.float32)
    depth[1, :4] = [0, -1, np.nan, np.inf]
    data = {
        "uv": [639.5, 359.5],
        "hit_z_m": 0.5,
        "checks": [[x * 20, 0, 0.5] for x in range(24)],
    }
    z, hit, errors = validate_depth(depth, data)
    assert np.isnan(z[1, :4]).all()
    assert hit == 0.5 and errors == [0] * 25
    with pytest.raises(ValueError, match="resolution"):
        validate_depth(depth.T, data)
    with pytest.raises(ValueError, match="left"):
        validate_depth(depth, dict(data, uv=[-0.1, 1]))
    with pytest.raises(ValueError, match="Invalid depth"):
        validate_depth(depth, dict(data, uv=[2, 1]))
    with pytest.raises(ValueError, match="mismatch"):
        validate_depth(depth, dict(data, hit_z_m=0.502))
    with pytest.raises(ValueError, match="Missing"):
        validate_depth(depth, dict(data, checks=[]))
