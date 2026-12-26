"""Independent checks of the published paired experiments without MuJoCo or Blender."""

import json
import statistics
import unittest

from demo.agent_server import DOCS, PUBLIC


class ContactResearch(unittest.TestCase):
    def test_bundles(self):
        for path in (
            "contact-study.html",
            "contact-study.css",
            "contact-study.js",
            "data/contact/transfer.json",
        ):
            self.assertIn(path, PUBLIC)
            self.assertTrue((DOCS / path).is_file())
        for name in ("evaluation", "replication", "damping", "damping-replication"):
            with self.subTest(file=name):
                path = f"data/contact/{name}.json"
                self.assertIn(path, PUBLIC)
                self.audit(json.loads((DOCS / path).read_text()), name.startswith("damping"))

    def audit(self, bundle, follow_up):
        base = 94000 if follow_up else 82000
        seeds = {base + 100 * k + j for k in range(4) for j in range(32)}
        by_mode = {}
        blind = []
        for row in bundle["trials"]:
            if row.get("blind"):
                blind.append(row)
                continue
            mode = by_mode.setdefault(row["mode"], {})
            self.assertNotIn(row["seed"], mode)
            mode[row["seed"]] = row
        self.assertEqual(len(blind), 0 if follow_up else 8)
        self.assertEqual(len(by_mode), 6)
        for row in blind:
            ctrl = by_mode["spring"][row["seed"]]
            self.assertEqual(row["updates"], 0)
            for key in ("mae_n", "peak_n", "hold_n", "touch_ms", "loss_ms"):
                self.assertEqual(row[key], ctrl[key])
        pooled = bundle["summary"]["pooled"]
        for mode, group in by_mode.items():
            self.assertEqual(set(group), seeds)
            measures = pooled["metrics"][mode]
            for key in ("mae_n", "hold_n", "axial_n", "axial_hold_n"):
                self.assertAlmostEqual(
                    statistics.fmean(row[key] for row in group.values()), measures[key]
                )
            self.assertAlmostEqual(
                statistics.fmean(abs(row["touch_ms"]) for row in group.values()), measures["timing_ms"]
            )
            peaks = [row["peak_n"] for row in group.values()]
            self.assertAlmostEqual(
                statistics.quantiles(peaks, n=100, method="inclusive")[94], measures["peak_p95_n"]
            )
            self.assertEqual(max(peaks), measures["worst_peak_n"])
            self.assertEqual(sum(row["loss_ms"] > 0 for row in group.values()), measures["loss_cases"])
        selected = "combined" if follow_up else "rim"
        effect = (pooled["effects"]["spring"] if follow_up else pooled["effects"])["mae_n"]
        gains = [by_mode["spring"][i]["mae_n"] - by_mode[selected][i]["mae_n"] for i in seeds]
        self.assertEqual(sum(v > 0 for v in gains), effect["wins"])
        self.assertAlmostEqual(statistics.fmean(gains), effect["reduction"])
        ctrl = pooled["metrics"]["spring"]
        treatment = pooled["metrics"][selected]
        passed = (
            treatment["mae_n"] <= 0.80 * ctrl["mae_n"]
            and effect["interval"][0] > 0
            and treatment["hold_n"] <= ctrl["hold_n"] + 0.025
            and treatment["peak_p95_n"] <= ctrl["peak_p95_n"] + 0.15
        )
        self.assertIs(bundle["summary"]["passed"], passed)
        self.assertIs(passed, follow_up)
