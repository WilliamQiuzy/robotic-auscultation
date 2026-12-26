"""Independent geometry, identification, causality and experiment checks."""

import mujoco as mj
import numpy as np
import pytest

from demo.contact.depth import GRID, LENGTHS
from demo.contact.probe_experiment import analyze, jobs
from demo.contact.probe_trials import (
    DELAY,
    Measurements,
    condition,
    first_returns,
    simulate,
)
from demo.contact.ray_calibration import Observation, Pairs, intersections
from demo.contact.simulate import TARGET, model_xml
from demo.contact.trial import REFERENCE, make_case, shared_ik


def test_gated_intersections_match_direct_first_returns():
    model = mj.MjModel.from_xml_string(model_xml(camera_head=True))
    data = mj.MjData(model)
    n = len(GRID)
    hit = np.empty(n, dtype=np.int32)
    distance = np.empty(n)
    seen = np.zeros((2, n), bool)
    for tick in range(0, 3041, 40):
        data.qpos[:7] = shared_ik()(REFERENCE[tick])
        data.mocap_pos[0] = TARGET
        mj.mj_forward(model, data)
        first_returns(model, data, hit, distance)
        pad = data.body("pad")
        z, j = intersections(pad.xpos, pad.xmat.reshape(3, 3))
        keep = np.isfinite(z)
        np.testing.assert_allclose(z[keep], (distance / LENGTHS)[keep], rtol=0, atol=1e-9)
        assert np.all(hit[keep] == 2)
        seen[0] |= keep & (j == 0)
        seen[1] |= keep & (j < 0)
    assert seen.all(axis=0).sum() >= 10


def test_same_ray_difference_recovers_radius_despite_arbitrary_pixel_offsets():
    n = len(GRID)
    truth = np.linspace(-0.004, 0.003, n)
    z = np.linspace(0.2, 0.25, n)
    j = np.linspace(-2, -3, n)
    pairs = Pairs()
    for _ in range(6):
        pairs.observe(z + truth + j * 0.001, z, j)
    pairs.fit("paired")
    assert pairs.radius_delta == 0
    assert pairs.crossings == 0
    for _ in range(2):
        pairs.observe(z + truth, z, np.zeros(n))
    np.testing.assert_allclose(pairs.fit("paired"), truth, atol=1e-12)
    assert pairs.radius_delta == pytest.approx(0.001)
    assert pairs.crossings == n
    assert not np.allclose(pairs.fit("shuffled"), truth)


def test_insufficient_valid_rays_cannot_activate_a_correction():
    pairs = Pairs()
    z = np.full(len(GRID), 0.3)
    obs = np.full(len(GRID), np.nan)
    obs[:4] = 0.301
    obs[6:] = 0.36
    for _ in range(6):
        pairs.observe(obs, z, np.zeros(len(z)))
    assert not pairs.fit("paired").any()


def test_delay_and_input_contract():
    stream = Measurements(make_case(121300, "standard"), condition("joint", 121300), "paired")
    stream.capture(stream.model, stream.data, 0)
    assert all(stream.poll(tick) is None for tick in range(DELAY))
    obs = stream.poll(DELAY)
    assert isinstance(obs, Observation)
    assert set(vars(obs)) == {"joints", "depth"}
    assert obs.joints.shape == (8,) and obs.depth.shape == (121,)
    assert stream.poll(DELAY) is None


@pytest.mark.parametrize(
    ("group", "seed", "arm"), [("outage", 121500, "paired"), ("clean", 121000, "ideal")]
)
def test_controls_match_when_calibration_is_absent(group, seed, arm):
    _, ref, _ = simulate(group, seed, "released")
    _, rows, _ = simulate(group, seed, arm)
    np.testing.assert_allclose(rows, ref, atol=1e-12, rtol=0)


def test_seeds_and_pairing():
    pilot, heldout = ({seed for _, seed, _ in jobs(dev)} for dev in (True, False))
    assert not pilot & heldout
    assert (len(pilot), len(heldout)) == (24, 240)
    with pytest.raises(ValueError, match="unpaired"):
        analyze([], False)


def test_stepped_projection_is_nearest_layer_without_guide_occlusion():
    from demo.contact.probe_replay import stepped
    from demo.contact.stepped_experiment import stepped_scene

    model = stepped_scene(make_case(121300, "standard").surface, 0.0)
    data = mj.MjData(model)
    hit = np.empty(len(GRID), dtype=np.int32)
    dist = np.empty(len(GRID))
    counts = np.zeros(2, dtype=int)
    for tick in range(1200, 2520, 80):
        data.qpos[:7] = shared_ik()(REFERENCE[tick])
        data.mocap_pos[0] = TARGET
        mj.mj_forward(model, data)
        first_returns(model, data, hit, dist)
        pad = data.body("pad")
        z, j = stepped(pad.xpos, pad.xmat.reshape(3, 3))
        # Last two geoms are the unmodeled guide bushings.
        valid = np.isfinite(z) & (hit < model.ngeom - 2)
        np.testing.assert_allclose(z[valid], (dist / LENGTHS)[valid], atol=1e-9, rtol=0)
        counts += [(valid & (j == 0)).sum(), (valid & (j < 0)).sum()]
    assert min(counts) > 50
