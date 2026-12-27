"""Recompute the published decisions without importing the experiment code."""

import json
import unittest
from itertools import combinations, product
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1] / "docs/data/transfer"


def read(name):
    return json.loads((ROOT / (name + ".json")).read_text())


class TestTransferEvidence(unittest.TestCase):
    def interval(self, values, effect):
        sampled = np.random.default_rng(4261).choice(values, (30000, len(values)))
        bounds = np.percentile(sampled.mean(axis=1), [5 / 6, 100 - 5 / 6])
        np.testing.assert_allclose(bounds, effect["interval"], atol=1e-9)
        self.assertAlmostEqual(np.mean(values), effect["mean"])
        self.assertEqual(sum(np.array(values) > 0), effect["wins"])
        return bounds[0] > 0

    def test_materials_and_displacement(self):
        pilot, test = read("pilot"), read("evaluation")
        dev = {r["material"] for r in pilot["stage"]}
        # Preserve acquisition order so the seeded resamples select the same materials.
        labels = list(dict.fromkeys(r["material"] for r in test["stage"]))
        self.assertEqual((len(dev), len(labels), dev.intersection(labels)), (5, 21, set()))
        group = test["summary"]["stage"]
        keys = [(r["material"], r["pose"], r["gap"], r["mhz"], r["start"]) for r in test["stage"]]
        self.assertCountEqual(
            keys, product(labels, range(13), (0, 50, 100), (16, 80, 120), (650, 800, 1000))
        )
        primary = [r for r in test["stage"] if r["gap"] == 50 and r["mhz"] == 80]
        self.assertEqual(sum(r["n"] for r in primary), 13650)
        errors = {}
        for method in ("raw_mm", "half_mm", "full_mm", "lookup_mm"):
            per_material = []
            for label in labels:
                rows = [r for r in primary if r["material"] == label]
                avg = sum(r["n"] * r[method] for r in rows) / sum(r["n"] for r in rows)
                self.assertAlmostEqual(avg, group["materials"][label][method])
                per_material.append(avg)
            errors[method] = np.array(per_material)
            self.assertAlmostEqual(np.mean(per_material), group["primary"][method])
        tests = [
            self.interval(errors[k] - errors["lookup_mm"], group["effects"][k])
            for k in ("raw_mm", "half_mm", "full_mm")
        ]
        self.assertTrue(all(tests) and group["passed"])
        self.assertLessEqual(errors["lookup_mm"].mean(), 0.9 * errors["raw_mm"].mean())

    def test_sensor_results(self):
        d = read("evaluation")
        for name in ("S5", "S4"):
            group = d["summary"][name]
            self.assertEqual([r["scene"] for r in d[name]], list(range(8)))
            self.assertEqual(sum(r["pixels"] for r in d[name]), 363793 if name == "S5" else 386346)
            values = {}
            for method, stats in group["scores"].items():
                values[method] = np.array([r["metrics"][method]["mae"] for r in d[name]])
                self.assertAlmostEqual(values[method].mean(), stats["mae"])
                self.assertAlmostEqual(
                    np.mean([r["metrics"][method]["p95"] for r in d[name]]), stats["p95"]
                )
            bounds = [
                self.interval(values[k] - values["combined"], group["effects"][k])
                for k in ("raw", "pixel", "nearest")
            ]
            checks = [
                all(bounds),
                values["combined"].mean() <= 0.9 * values["raw"].mean(),
                group["scores"]["combined"]["p95"] <= group["scores"]["raw"]["p95"] + 1,
            ]
            self.assertEqual(all(checks), group["passed"])
            self.assertEqual(group["passed"], name == "S5")

    def test_trial_matching_and_regions(self):
        old, dev, new = [read(k)["trials"] for k in ("replay", "motion-pilot", "motion")]
        self.assertEqual((len(old), len(dev), len(new)), (320, 360, 1200))

        def centers(rows):
            return {
                (r["scene"], r["site"], r["seed"], r["row"], r["col"])
                for r in rows
                if r["row"] is not None
            }

        self.assertEqual(centers(old), centers(dev))
        original = {"spring", "released", "ideal", "paired", "regularized", "partial", "hybrid", "bank"}
        arms = {"spring", "released", "paired", "full_motion", "half_motion", "guarded"}
        measured = arms | {"bank", "hybrid", "bank_guarded"}
        for rows, expected, count in [
            (old, original, 40),
            (dev, measured, 40),
            ([r for r in new if r["group"] == "measured"], measured, 80),
        ]:
            self.assertEqual(len(centers(rows)), count)
            for arm in expected:
                subset = [r for r in rows if r["arm"] == arm]
                self.assertEqual(len(subset), count)
                self.assertEqual(centers(subset), centers(rows))
        for i in range(8):
            points = [(y, x) for scene, _, _, y, x in centers(old) | centers(new) if scene == i]
            self.assertEqual(len(points), 15)
            for (y, x), (v, u) in combinations(points, 2):
                self.assertGreater(max(abs(y - v), abs(x - u)), 10)
        for k, name in enumerate(("joint", "transfer")):
            self.assertCountEqual(
                [(r["seed"], r["arm"]) for r in new if r["group"] == name],
                product(range(164000 + k * 100, 164040 + k * 100), arms),
            )

    def test_closed_loop_decisions(self):
        def check(group, rows, reference, n):
            times = {}
            for arm, reported in group["metrics"].items():
                cases = [r for r in rows if r["arm"] == arm]
                times[arm] = np.array(
                    [np.mean([abs(r["touch_ms"]) for r in cases if r["scene"] == i]) for i in range(n)]
                )
                np.testing.assert_allclose(times[arm], reported["scene_ms"])
                self.assertAlmostEqual(times[arm].mean(), reported["timing_ms"])
                self.assertAlmostEqual(np.mean([r["mae_n"] for r in cases]), reported["mae_n"])
                if reference == "guarded":
                    self.assertAlmostEqual(
                        np.percentile([r["axial_peak_n"] for r in cases], 95), reported["axial_p95"]
                    )
                    self.assertEqual(sum(bool(r["abs_updates"]) for r in cases), reported["accepted"])
                    self.assertEqual(sum(r["saturated"] for r in cases), reported["saturated"])
                else:
                    self.assertEqual(sum(r["saturated_ms"] > 0 for r in cases), reported["saturated"])
            return {
                a: self.interval(times[a] - times[reference], result)
                for a, result in group["effects"].items()
            }

        old = read("replay")
        effects = check(old["summary"], old["trials"], "hybrid", 8)
        self.assertFalse(old["summary"]["passed"] or any(effects.values()))
        motion = read("motion")
        summary = motion["summary"]
        effect = {
            name: check(summary[name], [r for r in motion["trials"] if r["group"] == name], "guarded", n)
            for name, n in [("measured", 8), ("joint", 40), ("transfer", 40)]
        }
        measured = summary["measured"]["metrics"]
        joint = summary["joint"]["metrics"]
        guard, spring = measured["guarded"], measured["spring"]
        self.assertEqual(guard["accepted"], 0)
        self.assertFalse(effect["measured"]["spring"])
        self.assertLess(summary["transfer"]["effects"]["paired"]["interval"][1], 0)
        checks = {
            "transfer": effect["measured"]["paired"] and effect["measured"]["hybrid"],
            "timing": guard["timing_ms"] <= spring["timing_ms"] + 10,
            "waveform": guard["mae_n"] <= spring["mae_n"] + 0.005,
            "axial": guard["axial_p95"] <= spring["axial_p95"] + 0.15,
            "retention": joint["guarded"]["timing_ms"] <= joint["paired"]["timing_ms"] + 10,
        }
        self.assertEqual(checks, summary["criteria"])
        self.assertTrue(all(checks.values()) and summary["passed"])

    def test_two_anchor_challenge(self):
        data = read("split")
        self.assertEqual(len(data["trials"]), 2240)
        arms = ("spring", "released", "paired", "regularized", "guarded", "half_motion", "split")
        sizes = [("joint", 80), ("transfer", 80), ("variable", 80), ("uniform", 40), ("S4", 40)]
        self.challenge(data, arms, sizes, 171000, "split")

    def test_observation_support(self):
        data = read("support")
        self.assertEqual(len(data["trials"]), 2160)
        arms = ("spring", "paired", "regularized", "guarded", "split", "supported")
        sizes = [
            ("joint", 80),
            ("transfer", 80),
            ("variable", 80),
            ("uniform", 40),
            ("S4", 40),
            ("S5", 40),
        ]
        self.challenge(data, arms, sizes, 181000, "supported")
        previous = [
            r
            for k in ("replay", "motion", "split")
            for r in read(k)["trials"]
            if r["row"] is not None and r["arm"] == "spring"
        ]
        for i in range(8):
            taken = [(r["row"], r["col"]) for r in previous if r["scene"] == i]
            self.assertEqual(len(taken), 20)
            for arm in arms:
                region = [
                    (r["row"], r["col"])
                    for r in data["trials"]
                    if r["scene"] == i and r["arm"] == arm and r["group"] in ("S4", "S5")
                ]
                self.assertEqual(len(region), 10)
                if arm == "spring":
                    expected = region
                self.assertEqual(region, expected)
            for a, b in list(product(taken, region)) + list(combinations(region, 2)):
                self.assertGreater(max(abs(a[0] - b[0]), abs(a[1] - b[1])), 10)

    def challenge(self, data, arms, sizes, first_seed, candidate):
        summary = data["summary"]
        gains, timing, force = {}, {}, {}
        for k, (group, n) in enumerate(sizes):
            start = first_seed + 1000 * k
            rows = [r for r in data["trials"] if r["group"] == group]
            self.assertCountEqual(
                [(r["seed"], r["arm"]) for r in rows], product(range(start, start + n), arms)
            )
            clusters = {}
            for a in arms:
                cases = [r for r in rows if r["arm"] == a]
                reported = summary[group]["metrics"][a]
                timing[group, a] = np.mean([abs(r["touch_ms"]) for r in cases])
                force[group, a] = np.mean([r["mae_n"] for r in cases])
                self.assertAlmostEqual(timing[group, a], reported["timing_ms"])
                self.assertAlmostEqual(force[group, a], reported["mae_n"])
                self.assertEqual(sum(bool(r["abs_updates"]) for r in cases), reported["accepted"])
                clusters[a] = np.array(
                    [
                        np.mean([abs(r["touch_ms"]) for r in cases if r["scene"] == i])
                        for i in range(8 if group in ("S4", "S5") else n)
                    ]
                )
                np.testing.assert_allclose(clusters[a], reported["scene_ms"])
            gains[group] = self.interval(
                clusters["guarded"] - clusters[candidate], summary[group]["effects"]["guarded"]
            )
        criteria = {
            "transfer": gains["transfer"]
            and timing["transfer", "guarded"] - timing["transfer", candidate] >= 20,
            "variable": gains["variable"],
            "joint": timing["joint", candidate] <= timing["joint", "paired"] + 15,
            "S4": timing["S4", candidate] <= timing["S4", "spring"] + 10,
            "waveform": all(
                force[k, candidate] <= force[k, "guarded"] + 0.005
                for k, _ in sizes
                if k != "uniform" or candidate == "supported"
            ),
        }
        if candidate == "supported":
            criteria.update(
                uniform=timing["uniform", candidate] <= timing["uniform", "paired"] + 15,
                S5=timing["S5", candidate] <= timing["S5", "spring"] + 10,
                regularized=all(
                    timing[k, candidate] <= timing[k, "regularized"] + 10
                    for k in ("joint", "transfer", "variable", "uniform")
                ),
            )
        self.assertEqual(criteria, summary["criteria"])
        self.assertEqual(all(criteria.values()), summary["passed"])
