"""Independent accounting for the camera replay. Requires only the published bundles."""

import json
import unittest
from itertools import product
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1] / "docs/data"


def load(name):
    return json.loads((ROOT / f"{name}.json").read_text())


class TestOcclusionStudy(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        study = load("occlusion/results")
        cls.results = study["records"]
        cls.summary = study["summary"]

    def contrast(self, base, method, reported):
        delta = np.array(base) - np.array(method)
        clusters = delta.reshape(8, 5).mean(axis=1)
        samples = np.random.default_rng(7013).choice(clusters, size=(30000, 8))
        bounds = np.percentile(samples.mean(axis=1), [5 / 12, 100 - 5 / 12])
        np.testing.assert_allclose(bounds, reported["interval"], atol=1e-8)
        self.assertEqual(sum(delta > 0), reported["wins"])
        self.assertEqual(sum(clusters > 0), reported["scene_wins"])
        self.assertAlmostEqual(delta.mean(), reported["mean"])
        return bounds[0] > 0

    def test_pairing_and_no_patch_reuse(self):
        previous = load("transfer/support")["trials"]
        baseline = {r["seed"]: r for r in previous if r["arm"] == "spring" and r["row"] is not None}
        occupied = set()

        def pixels(r):
            return {(r["scene"], r["row"] + a, r["col"] + b) for a, b in product(range(-5, 6), repeat=2)}

        for name in ("replay", "motion", "split"):
            for r in load("transfer/" + name)["trials"]:
                if r["arm"] == "spring" and r["row"] is not None:
                    occupied.update(pixels(r))
        expected = product((True, False), ("S4", "S5"), range(8), range(5))
        self.assertCountEqual(
            [(r["fresh"], r["source"], r["scene"], r["site"]) for r in self.results], expected
        )
        seeds = set()
        priors = set()
        for r in self.results:
            self.assertFalse(occupied & pixels(r))
            occupied.update(pixels(r))
            prior = r["calibration"]
            priors.add(prior["seed"])
            self.assertEqual(prior["visual_mm"], 0.0)
            groups = r["groups"]
            self.assertEqual(
                set(groups), {"new", "drift", "changed"} if r["fresh"] else {"original", "repeat"}
            )
            for name, arms in groups.items():
                self.assertEqual({a["seed"] for a in arms.values()}, {arms["spring"]["seed"]})
                self.assertEqual({v["arm"] for v in arms.values()}, set(arms))
                seeds.add(arms["spring"]["seed"])
                if name == "original":
                    old = baseline[arms["spring"]["seed"]]
                    self.assertEqual(
                        (old["row"], old["col"], old["group"]), (r["row"], r["col"], r["source"])
                    )
                    for stat in ("touch_ms", "loss_ms", "mae_n", "axial_peak_n"):
                        self.assertAlmostEqual(arms["spring"][stat], old[stat])
                if name in ("drift", "changed"):
                    self.assertEqual(arms["spring"], groups["new"]["spring"])
        self.assertEqual((len(priors), len(seeds), len(priors & seeds)), (160, 240, 0))

    def test_primary_gates_and_negative_control(self):
        for src in ("S4", "S5"):
            for group in ("original", "repeat", "new", "drift", "changed"):
                series = sorted(
                    [r for r in self.results if r["source"] == src and group in r["groups"]],
                    key=lambda r: (r["scene"], r["site"]),
                )
                records = [r["groups"][group] for r in series]
                report = self.summary[src][group]
                times = {}
                for key, stats in report["metrics"].items():
                    trials = [r[key] for r in records]
                    times[key] = np.abs([r["touch_ms"] for r in trials])
                    self.assertAlmostEqual(times[key].mean(), stats["timing_ms"])
                    self.assertAlmostEqual(np.mean([r["mae_n"] for r in trials]), stats["mae_n"])
                    self.assertAlmostEqual(
                        np.percentile([r["axial_peak_n"] for r in trials], 95), stats["axial_p95"]
                    )
                    self.assertEqual(sum(r["loss_ms"] > 0 for r in trials), stats["loss_cases"])
                    self.assertEqual(sum(r["touch_ms"] == 7350 for r in trials), stats["misses"])
                gains = {
                    k: self.contrast(times[k], times["matched"], report["effects"][k])
                    for k in times
                    if k != "matched"
                }
                trials = [r["matched"] for r in records]
                active = sum(
                    r["locked"]
                    and r["exposure"] == 2.08
                    and r["touch_ms"] + 2650 > 2160
                    and r["visual_mm"] >= 0.1
                    for r in trials
                )
                self.assertEqual(active, report["geometry"]["active"])
                for key in ("tool", "clear"):
                    precision = sum(r["mask"][key + "_correct"] for r in trials) / sum(
                        r["mask"][key] for r in trials
                    )
                    self.assertAlmostEqual(precision, report["geometry"][key + "_precision"])
                    self.assertGreaterEqual(precision, 0.98)
                if group in ("original", "new"):
                    self.assertTrue(gains["probe"])
                if group == "drift":
                    self.assertTrue(gains["stored"])
                elif group == "changed":
                    self.assertFalse(gains["spring"])
                else:
                    matched, ref = [report["metrics"][k] for k in ("matched", "spring")]
                    self.assertTrue(gains["spring"])
                    self.assertGreaterEqual(active, 36)
                    self.assertLessEqual(matched["timing_ms"], 0.75 * ref["timing_ms"])
                    self.assertGreaterEqual(report["effects"]["spring"]["scene_wins"], 6)
                    self.assertLessEqual(matched["mae_n"], ref["mae_n"] + 0.005)
                    self.assertLessEqual(matched["axial_p95"], ref["axial_p95"] + 0.15)
                    self.assertEqual(matched["misses"], 0)
                    self.assertLessEqual(matched["loss_cases"], ref["loss_cases"] + 2)
                    self.assertTrue(all(report["checks"].values()))
        self.assertTrue(all(self.summary[k] for k in ("primary", "contrast", "drift")))

    def test_replay_frames_match_original_trials(self):
        tr = load("occlusion/trace")
        self.assertEqual((tr["delay"], tr["period"]), (80, 40))
        truth = {
            r["groups"]["original"]["matched"]["seed"]: r["groups"]["original"]["matched"]
            for r in self.results
            if not r["fresh"]
        }
        self.assertCountEqual([t["seed"] for t in tr["traces"]], truth.keys())
        for t in tr["traces"]:
            row = truth[t["seed"]]
            self.assertEqual((t["touch_ms"], t["freeze_ms"]), (row["touch_ms"], 2160))
            self.assertEqual({len(t[k]) for k in ("masks", "position_mm", "visual_mm", "force_n")}, {75})
            self.assertTrue(all(len(s) == 121 and set(s) <= set("012456") for s in t["masks"]))
            frozen = [int(v) & 4 for v in t["masks"][52]]
            self.assertEqual(sum(frozen) // 4, row["matches"])
            self.assertTrue(all([int(v) & 4 for v in s] == frozen for s in t["masks"][52:]))
            self.assertEqual(max(map(abs, t["visual_mm"][:43])), 0.0)
            self.assertGreater(max(map(abs, t["visual_mm"][:53])), 0.01)

    def test_alignment(self):
        baseline = load("occlusion/registration")
        self.assertEqual(len(baseline["records"]), 320)
        data = load("occlusion/alignment")
        self.assertEqual(len(data["records"]), 560)
        for src in ("S4", "S5"):
            rows = sorted(
                [r for r in data["records"] if r["source"] == src and r["condition"] == "diagonal"],
                key=lambda r: (r["scene"], r["site"]),
            )
            self.assertEqual(len(rows), 40)
            summary = data["summary"][src + "-new-diagonal"]
            self.assertEqual(
                summary["correct"], sum(r["registered"]["predicted"] == r["shift"] for r in rows)
            )
            times = {}
            for name in ("spring", "matched", "stored", "registered"):
                times[name] = np.abs([r[name]["touch_ms"] for r in rows])
                self.assertAlmostEqual(times[name].mean(), summary["metrics"][name]["timing_ms"])
            gains = {
                name: self.contrast(times[name], times["registered"], summary["effects"][name])
                for name in ("spring", "matched", "stored")
            }
            active = sum(
                r["registered"]["pre_touch"] and r["registered"]["visual_mm"] >= 0.1 for r in rows
            )
            self.assertEqual((summary["correct"], summary["active"], active), (40, 40, 40))
            self.assertTrue(gains["spring"])
            self.assertLessEqual(times["registered"].mean(), 0.75 * times["spring"].mean())
            self.assertEqual(gains["matched"], src == "S4")
            self.assertEqual(
                {k for k, passed in summary["checks"].items() if not passed},
                set() if src == "S4" else {"unregistered"},
            )
            for r in rows:
                self.assertEqual(list(map(abs, r["shift"])), [2, 2])
                self.assertEqual(len({r[k]["seed"] for k in times}), 1)
