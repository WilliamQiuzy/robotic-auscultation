"""Rescore the archived optical observations and paired effects without MuJoCo."""

import base64
import json
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1] / "docs/data"


def load(name):
    return json.loads((ROOT / f"{name}.json").read_text())


class TestVisit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.check = load("first-visit/confirmation")
        cls.replay = load("first-visit/replay")
        cls.old = load("occlusion/results")["records"]

    def test_archive_identity_and_no_target_history_in_live(self):
        self.assertEqual(len(self.replay["records"]), 160)
        baseline = {r["calibration"]["seed"]: r for r in self.old}
        for r in self.replay["records"]:
            prior = r["prior"]
            old = baseline[prior["seed"]]
            self.assertEqual(prior, old["calibration"])
            self.assertEqual(set(r["groups"]), set(old["groups"]))
            for group, arms in r["groups"].items():
                for name in ("spring", "matched", "stored", "phase"):
                    if name in old["groups"][group] and name in arms:
                        for k in (
                            "seed",
                            "touch_ms",
                            "mae_n",
                            "loss_ms",
                            "axial_peak_n",
                            "visual_mm",
                        ):
                            self.assertEqual(
                                arms[name][k], old["groups"][group][name][k]
                            )
                if group == "original":
                    self.assertFalse(arms["dark"]["ready"])
                    self.assertEqual(arms["dark"]["visual_mm"], 0)
                    for k in ("touch_ms", "mae_n", "loss_ms", "axial_peak_n"):
                        self.assertEqual(arms["spring"][k], arms["dark"][k])

    def test_nonoverlap(self):
        centers = {
            (r["source"], r["scene"], r["site"], r["fresh"]): (r["row"], r["col"])
            for r in self.old
        }
        occupied = set()

        def patch(scene, y, x):
            return {
                (scene, i, j) for i in range(y - 5, y + 6) for j in range(x - 5, x + 6)
            }

        for v in load("occlusion/alignment")["records"]:
            y, x = centers[v["source"], v["scene"], v["site"], v["fresh"]]
            dy, dx = v["shift"]
            occupied.update(patch(v["scene"], y + dy, x + dx))
        for key in ("replay", "motion", "split"):
            for v in load("transfer/" + key)["trials"]:
                if v["arm"] == "spring" and v["row"] is not None:
                    occupied.update(patch(v["scene"], v["row"], v["col"]))
        cases = self.check["records"]
        self.assertEqual(len(cases), 80)
        seeds = set()
        for v in cases:
            p = patch(v["scene"], v["row"], v["col"])
            self.assertFalse(occupied & p)
            occupied.update(p)
            seed = 911000 + 1000 * (v["source"] == "S5") + 5 * v["scene"] + v["site"]
            self.assertNotIn(seed, seeds)
            seeds.add(seed)
            self.assertEqual(v["prior"]["seed"], seed + 310000)
            self.assertEqual(v["prior"]["visual_mm"], 0.0)
            self.assertEqual(
                set(v["groups"]),
                {"clean", "constant", "early", "ramp", "mount", "late", "outage"},
            )
            for g in v["groups"].values():
                self.assertEqual({item["seed"] for item in g.values()}, {seed})
                self.assertEqual(g["spring"], v["groups"]["clean"]["spring"])

    def test_timing_and_contact(self):
        passes = []
        for src in ("S4", "S5"):
            rows = sorted(
                [r for r in self.check["records"] if r["source"] == src],
                key=lambda r: (r["scene"], r["site"]),
            )
            self.assertEqual(
                [(r["scene"], r["site"]) for r in rows],
                [(i, j) for i in range(8) for j in range(5)],
            )
            for name, s in self.check["summary"][src].items():
                group = [r["groups"][name] for r in rows]

                def values(arm, key, group=group):
                    return np.array([r[arm][key] for r in group])

                active = sum(
                    r["live"]["start_ms"] is not None
                    and r["live"]["start_ms"] < 2650 + r["live"]["touch_ms"]
                    and r["live"]["visual_mm"] >= 0.1
                    for r in group
                )
                self.assertEqual(active, s["active"])
                times = {arm: abs(values(arm, "touch_ms")) for arm in group[0]}
                for arm, t in times.items():
                    m = s["metrics"][arm]
                    self.assertAlmostEqual(t.mean(), m["timing_ms"])
                    self.assertEqual(sum(values(arm, "loss_ms")), m["loss_ms"])
                    self.assertAlmostEqual(values(arm, "mae_n").mean(), m["mae_n"])
                    self.assertAlmostEqual(
                        np.percentile(values(arm, "axial_peak_n"), 95), m["axial_p95"]
                    )
                gates = {
                    "active": active >= 36,
                    "no_misses": not np.any(times["live"] == 7350),
                }
                for arm in ("spring", "stored"):
                    delta = times[arm] - times["live"]
                    clusters = np.array(
                        [np.mean(delta[5 * i : 5 * i + 5]) for i in range(8)]
                    )
                    sampled = np.random.default_rng(8245).choice(clusters, (30000, 8))
                    ci = np.percentile(sampled.mean(axis=1), [0.15625, 99.84375])
                    effect = s["effects"][arm]
                    np.testing.assert_allclose(ci, effect["interval"], atol=1e-7)
                    self.assertEqual(effect["wins"], int(sum(delta > 0)))
                    self.assertEqual(effect["scene_wins"], int(sum(clusters > 0)))
                    gates[arm + "_timing"] = bool(
                        ci[0] > 0
                        and sum(clusters > 0) >= 6
                        and np.mean(times["live"]) <= 0.8 * np.mean(times[arm])
                    )
                    gates[arm + "_contact"] = bool(
                        np.mean(values("live", "mae_n"))
                        <= np.mean(values(arm, "mae_n")) + 0.005
                        and np.percentile(values("live", "axial_peak_n"), 95)
                        <= np.percentile(values(arm, "axial_peak_n"), 95) + 0.15
                        and sum(values("live", "loss_ms") > 0)
                        <= sum(values(arm, "loss_ms") > 0) + 2
                    )
                self.assertEqual(gates, s["checks"])
                if name in ("clean", "constant", "early", "ramp"):
                    passes.extend(gates.values())
        self.assertEqual(all(passes), self.check["summary"]["pass"])

    def test_frame_time_alignment(self):
        data = load("first-visit/trace")
        self.assertEqual(
            (data["period"], data["delay"], data["rows"], data["cols"]),
            (40, 80, 37, 27),
        )
        sel = {
            r["source"]: r
            for r in self.check["records"]
            if r["scene"] == r["site"] == 0
        }
        self.assertCountEqual(
            [(t["source"], t["group"]) for t in data["traces"]],
            [(k, g) for k, v in sel.items() for g in v["groups"]],
        )
        for t in data["traces"]:
            live = sel[t["source"]]["groups"][t["group"]]["live"]
            self.assertEqual(
                (t["seed"], t["touch"]), (live["seed"], 2650 + live["touch_ms"])
            )
            self.assertEqual(len(t["frames"]), 75)
            for i, f in enumerate(t["frames"]):
                if i < 45:
                    self.assertEqual(f["cmd"], 0.0)
                missing = 13 <= i < 31 or (i >= 39 and t["group"] == "outage")
                if missing:
                    self.assertIsNone(f["image"])
                else:
                    self.assertEqual(
                        len(base64.b64decode(f["image"], validate=True)), 999
                    )
