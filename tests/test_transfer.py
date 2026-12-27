"""Contracts for real-data processing. These fixtures do not require camera files."""

from dataclasses import replace

import numpy as np
import pytest

from demo.transfer.estimate import ReferenceBank
from demo.transfer.experiment import paired, score
from demo.transfer.geometry import focal_profile, incidence
from demo.transfer.replay import patches
from demo.transfer.sources import Scene, verify
from demo.transfer.stage import BINS, RANGES, lookup, residual, samples


def test_stage_cancels_mounting_zero_and_obeys_gap():
    idx = np.arange(1700)
    curve = np.tile(507 + 0.4 * idx, (3, 1))
    np.testing.assert_allclose(residual(curve + 14, 50), 0, atol=1e-9)
    np.testing.assert_allclose(lookup(curve, curve + 8), 0, atol=1e-9)
    curve += 0.04 * idx
    np.testing.assert_allclose(residual(curve, 0), np.tile(0.1 * (RANGES - 900), (3, 1)), atol=1e-9)
    np.testing.assert_allclose(lookup(curve, curve), residual(curve, 0), atol=1e-9)
    assert np.isnan(residual(curve, 100)[:, 0]).all()
    assert np.isfinite(residual(curve, 100)[:, 1:]).all()
    curve[:, BINS[1] - 2 : BINS[1] + 1] = np.nan
    assert np.isnan(samples(curve, BINS)[:, 1]).all()


def test_reference_geometry_is_radial():
    h, w = 120, 160
    y, x = np.indices((h, w))
    xyz = np.stack((x - (w - 1) / 2, y - (h - 1) / 2, np.full_like(x, 240)), axis=-1)
    r = np.linalg.norm(xyz, axis=-1)
    example = Scene(np.stack([r] * 3), np.ones_like(r), r)
    fitted = min(focal_profile([example]), key=lambda p: p[1])[0]
    assert fitted == 240
    theta = incidence(r, fitted)
    expected = np.degrees(np.arccos(240 / r))
    assert np.nanpercentile(abs(theta - expected), 95) < 0.2
    assert np.isnan(theta[:4]).all()


def uniform():
    z = np.full((40, 40), 800.0)
    return Scene(np.stack([z + 10] * 3), np.ones_like(z), z)


def test_no_label_input_and_fallback():
    sample = uniform()
    bank = ReferenceBank([sample])
    result = bank.predict(sample.depth, sample.amplitude)
    np.testing.assert_allclose(result["combined"], 10.0)
    a = score(sample, bank, 0, 320)
    b = score(replace(sample, reference=sample.reference - 20), bank, 0, 320)
    assert a["metrics"]["combined"]["mae"] == pytest.approx(0)
    assert b["metrics"]["combined"]["mae"] == pytest.approx(20)
    sample.depth[0, 1, 2] = np.nan
    assert bank.predict(sample.depth, sample.amplitude)["combined"][1, 2] == 0
    assert score(sample, bank, 0, 320)["pixels"] == 1600
    with pytest.raises(ValueError, match="grids"):
        bank.predict(sample.depth[:, :20], sample.amplitude[:20])


def test_patches_are_valid_and_do_not_overlap():
    mask = np.ones((60, 60), dtype=bool)
    mask[10:14] = False
    used = np.zeros_like(mask)
    for y, x in patches(mask):
        patch = np.s_[y - 5 : y + 6, x - 5 : x + 6]
        assert mask[patch].all() and not used[patch].any()
        used[patch] = True
    assert used.sum() == 605


def test_bootstrap_unit_and_archive_checks(tmp_path):
    assert paired([2] * 8)["interval"] == [2.0, 2.0]
    (tmp_path / "S5.zip").write_bytes(b"wrong source")
    with pytest.raises(ValueError, match="mismatch"):
        verify(tmp_path, "S5")


def test_relative_motion_rejects_large_changes_and_cancels_fixed_range_bias():
    from demo.contact.depth import RAYS, RIM
    from demo.transfer.motion import RelativeRim

    start = np.linspace(0.43, 0.69, len(RIM))
    for gain in [0.5, 1.0]:
        tracker = RelativeRim(gain)
        for _ in range(9):
            tracker.update(start)
        shifted = start + 0.004 / RAYS[:, 0]
        shifted[np.flatnonzero(RIM)[:-8]] += 0.15
        tracker.update(shifted)
        assert tracker.estimate == pytest.approx(gain * 0.004)
        shifted[np.flatnonzero(RIM)[-1]] = np.nan
        tracker.update(shifted - 0.003 / RAYS[:, 0])
        assert tracker.estimate == pytest.approx(gain * 0.004)


def test_absolute_gate_can_revoke_trust():
    from types import SimpleNamespace

    from demo.contact.depth import FOOTPRINT, RAYS
    from demo.transfer.motion import GuardedRim

    gate = GuardedRim()
    ref = np.full(len(RAYS), 0.002)
    pairs = SimpleNamespace(matches=6, crossings=4, fit=lambda _: np.zeros(len(RAYS)))
    gate.absolute = SimpleNamespace(
        surface=SimpleNamespace(reference=ref), pairs=pairs, update=lambda _: None, estimate=0.003
    )
    obs = SimpleNamespace(depth=np.full(len(ref), 0.51))
    gate.update(obs)
    assert gate.trusted and gate.estimate == 0.003
    pairs.matches = 5
    gate.update(obs)
    assert not gate.trusted and gate.estimate == 0.0
    pairs.matches = 6
    ref[FOOTPRINT] = 0.010
    gate.update(obs)
    assert not gate.trusted
    ref[FOOTPRINT] = np.linspace(-0.005, 0.005, FOOTPRINT.sum())
    gate.update(obs)
    assert not gate.trusted
    ref[:] = np.nan
    ref[np.flatnonzero(FOOTPRINT)[:31]] = 0.0
    gate.update(obs)
    assert not gate.trusted and gate.used == 1


def test_split_checks_both_endpoints_before_using_midpoint():
    from types import SimpleNamespace

    from demo.contact.depth import RAYS
    from demo.transfer.motion import SplitRim

    gate = SplitRim()
    ref = np.full(len(RAYS), 0.006)
    bias = {"paired": 0.004 / RAYS[:, 0], "centered": np.zeros(len(RAYS))}
    pairs = SimpleNamespace(matches=8, crossings=5, fit=bias.get)
    surface = SimpleNamespace(reference=ref, anchor=0.006, estimate=0.007)
    gate.absolute = SimpleNamespace(surface=surface, pairs=pairs, update=lambda _: None, estimate=0.003)
    obs = SimpleNamespace(depth=np.full(len(ref), 0.5))
    gate.update(obs)
    assert gate.trusted and gate.used == 1
    assert gate.estimate == pytest.approx(0.005)
    ref[:] = 0.011
    gate.update(obs)
    assert not gate.trusted and gate.used == 1 and gate.estimate == 0


def test_supported_returns_to_zero_on_insufficient_evidence(monkeypatch):
    from demo.contact.depth import FOOTPRINT, RAYS
    from demo.contact.ray_calibration import CalibratedRim
    from demo.transfer.motion import SupportedRim

    def predictor(camera, candidate):
        camera.estimate = candidate

    monkeypatch.setattr(CalibratedRim, "update", predictor)
    gate = SupportedRim()
    gate.pairs.matches, gate.pairs.crossings = 6, 4
    monkeypatch.setattr(gate.pairs, "fit", lambda _: np.zeros(len(RAYS)))
    gate.update(0.002)
    assert gate.estimate == 0.0
    patch = np.full(len(RAYS), 0.003)
    gate.surface.reference = patch
    gate.update(0.002)
    assert gate.estimate == 0.002
    gate.pairs.crossings = 3
    gate.update(0.002)
    assert gate.estimate == 0
    gate.pairs.crossings = 4
    patch[:] = 0.0111
    gate.update(0.003)
    assert gate.estimate == 0
    patch[FOOTPRINT] = np.linspace(-0.006, 0.006, FOOTPRINT.sum())
    gate.update(0.003)
    assert gate.estimate == 0 and gate.used == 1
