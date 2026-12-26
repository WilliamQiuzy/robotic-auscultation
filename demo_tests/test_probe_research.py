"""Recount trial pairs and check the two declared timing intervals independently."""

import json
import statistics
import unittest

import numpy as np

from demo.agent_server import DOCS, PUBLIC


class ProbeEvidence(unittest.TestCase):
    def read(self, name):
        path = f"data/probe/{name}.json"
        if name != "development":
            self.assertIn(path, PUBLIC)
        return json.loads((DOCS / path).read_text())

    def test_scenes(self):
        primary = ["clean", "uniform", "spatial", "joint", "transfer", "outage"]
        for name, start, n, groups, arms in [
            ("development", 121000, 4, primary, 12),
            ("evaluation", 127000, 40, primary, 12),
            ("replication", 127000, 40, primary, 12),
            ("stepped", 133000, 40, ["joint", "transfer"], 6),
        ]:
            bundle = self.read(name)
            self.assertEqual(len(bundle["trials"]), len(groups) * n * arms)
            for i, group in enumerate(groups):
                with self.subTest(name=name, group=group):
                    result = bundle["summary"][group]
                    self.assertEqual(len(result["metrics"]), arms)
                    expected = set(range(start + i * 100, start + i * 100 + n))
                    by_arm = {}
                    for arm, stats in result["metrics"].items():
                        rows = {
                            r["seed"]: r
                            for r in bundle["trials"]
                            if r["group"] == group and r["arm"] == arm
                        }
                        self.assertEqual(set(rows), expected)
                        by_arm[arm] = rows
                        self.assertAlmostEqual(
                            stats["timing_ms"],
                            statistics.mean(abs(r["touch_ms"]) for r in rows.values()),
                        )
                        self.assertAlmostEqual(
                            stats["mae_n"], statistics.mean(r["mae_n"] for r in rows.values())
                        )
                        self.assertEqual(
                            stats["loss_cases"], sum(r["loss_ms"] > 0 for r in rows.values())
                        )
                    for key, entry in result["effects"].items():
                        diff = np.asarray(
                            [
                                abs(by_arm[key][s]["touch_ms"]) - abs(by_arm["paired"][s]["touch_ms"])
                                for s in sorted(expected)
                            ]
                        )
                        self.assertAlmostEqual(entry["mean_ms"], float(diff.mean()))
                        self.assertEqual(entry["wins"], int((diff > 0).sum()))
                        self.assertEqual(entry["losses"], int((diff < 0).sum()))
                        self.assertEqual(entry["ties"], int((diff == 0).sum()))
                        if (
                            name in ("evaluation", "replication")
                            and group == "joint"
                            and key in ("released", "affine")
                        ):
                            bootstrap = np.random.default_rng(681).choice(diff, (20000, 40)).mean(axis=1)
                            np.testing.assert_allclose(
                                entry["interval_ms"], np.quantile(bootstrap, [0.0125, 0.9875])
                            )
            if name in ("evaluation", "replication"):
                joint = bundle["summary"]["joint"]
                m = joint["metrics"]
                p, r = m["paired"], m["released"]
                decision = (
                    p["timing_ms"] <= 0.8 * r["timing_ms"]
                    and all(joint["effects"][k]["interval_ms"][0] > 0 for k in ("released", "affine"))
                    and p["mae_n"] <= r["mae_n"] + 0.005
                    and p["axial_p95_n"] <= r["axial_p95_n"] + 0.15
                )
                self.assertIs(bundle["summary"]["passed"], decision)

    def test_example(self):
        d = self.read("example")
        self.assertEqual([f["ms"] for f in d["frames"]], list(range(0, 3000, 40)))
        self.assertEqual(len(set(map(tuple, d["pixels"]))), 121)
        self.assertEqual(sum(d["disk"]), 45)
        for f in d["frames"]:
            self.assertEqual(len(f["z"]), 121)
            self.assertEqual([x is None for x in f["z"]], [x == "0" for x in f["labels"]])
        labels = "".join(f["labels"][60] for f in d["frames"]).replace("0", "")
        self.assertRegex(labels, r"^1+2+3+$")
        self.assertIsNone(d["frames"][0]["bias"])
        self.assertIsNotNone(d["frames"][-1]["radius"])
        for ext in ["html", "css", "js"]:
            self.assertIn("probe-study." + ext, PUBLIC)

    def test_followup(self):
        bundle = self.read("followup")
        self.assertEqual(len(bundle["trials"]), 960)
        for i, g in enumerate(("joint", "transfer", "stepped_joint", "stepped_transfer")):
            start = 139000 + 100 * i
            rows = {}
            summary = bundle["summary"][g]
            for arm in ("released", "released_lead", "paired", "lead", "regularized", "combined"):
                rows[arm] = {
                    r["seed"]: r for r in bundle["trials"] if r["group"] == g and r["arm"] == arm
                }
                self.assertEqual(set(rows[arm]), set(range(start, start + 40)))
                timing = statistics.mean(abs(r["touch_ms"]) for r in rows[arm].values())
                self.assertAlmostEqual(timing, summary["metrics"][arm]["timing_ms"])
            diff = [
                abs(rows["released"][s]["touch_ms"]) - abs(rows["combined"][s]["touch_ms"])
                for s in range(start, start + 40)
            ]
            draws = np.random.default_rng(681).choice(diff, (20000, 40)).mean(axis=1)
            limits = np.quantile(draws, [0.00625, 0.99375])
            np.testing.assert_allclose(summary["released_98_75_ms"], limits)

            def waveform(arm, rows=rows):
                return statistics.mean(r["mae_n"] for r in rows[arm].values())

            def peak(arm, rows=rows):
                return np.quantile([r["axial_peak_n"] for r in rows[arm].values()], 0.95)

            self.assertEqual(
                summary["passed"],
                bool(
                    limits[0] > 0
                    and waveform("combined") <= waveform("released") + 0.005
                    and peak("combined") <= peak("released") + 0.15
                ),
            )
