"""Check the public simulation bundle without licensed geometry or optional dependencies."""

import hashlib
import json
import math
import unittest
import xml.etree.ElementTree as ET

from demo.agent_server import DOCS, PUBLIC


class ContactBundle(unittest.TestCase):
    def test_two_curves_and_audio_share_the_same_clock(self):
        trace = json.loads((DOCS / "assets/contact/trace.json").read_text())
        n = trace["duration"] * trace["hz"]
        self.assertEqual(n, 1000)
        for key in ("force_n", "travel_mm", "audio_rms", "open_loop_n"):
            self.assertEqual(len(trace[key]), n)
            self.assertTrue(all(math.isfinite(x) for x in trace[key]))
        begin, end = (round(t * trace["hz"]) for t in trace["hold"])
        self.assertLess(trace["touch_s"], trace["hold"][0])
        self.assertGreater(trace["release_s"], trace["hold"][1])
        for key, expected in zip(("force_n", "open_loop_n"), trace["mae_n"]):
            self.assertEqual(trace[key][0], 0)
            self.assertEqual(trace[key][-1], 0)
            samples = trace[key][begin:end]
            self.assertGreater(min(samples), 0)
            # The published error comes from the original 1 kHz solver.
            estimate = sum(abs(x - trace["goal_n"]) for x in samples) / len(samples)
            self.assertAlmostEqual(estimate, expected, delta=0.006)
        self.assertLess(trace["mae_n"][0], trace["mae_n"][1])
        self.assertGreater(max(trace["audio_rms"]), 0)

    def test_registered_sensor_bundle(self):
        root = DOCS / "assets/contact"
        data = json.loads((root / "robotcam.json").read_text())
        trace = json.loads((root / "trace.json").read_text())
        camera, checks, frames = data["camera"], data["validation"], data["frames"]
        self.assertEqual((camera["width"], camera["height"]), (640, 360))
        self.assertEqual((data["fps"], len(frames)), (24, 240))
        self.assertEqual(len(frames), data["fps"] * trace["duration"])
        self.assertEqual(checks["samples"], 25 * len(frames))
        self.assertLessEqual(checks["max_error_mm"], 1)
        self.assertTrue(0 <= checks["median_error_mm"] <= checks["max_error_mm"])
        for i, p in enumerate(frames):
            self.assertEqual(set(p), {"uv", "first_mm", "visible"})
            self.assertTrue(0 < p["first_mm"] < 10000)
            self.assertTrue(0 <= p["uv"][0] < camera["width"])
            self.assertTrue(0 <= p["uv"][1] < camera["height"])
            self.assertIs(p["visible"], i < 39 or i >= 206)
        self.assertLess(frames[120]["first_mm"], frames[0]["first_mm"])
        self.assertEqual(set(data["panels"]), {"rgb", "depth", "scene"})
        for x, y, w, h in data["panels"].values():
            self.assertTrue(0 <= x < x + w <= 1920 and 0 <= y < y + h <= 1080)
            self.assertEqual(w * 9, h * 16)
        self.assertFalse(any(root.rglob("*.exr")))
        for name in ("trace.json", "cycle.mp4", "cover.jpg", "loop.webp"):
            self.assertEqual(
                data["sha256"][name], hashlib.sha256((root / name).read_bytes()).hexdigest()
            )

    def test_public_and_loopback_assets(self):
        for name in (
            "contact.js",
            "contact.css",
            "assets/architecture.svg",
            "assets/contact/cover.jpg",
            "assets/contact/cycle.mp4",
            "assets/contact/trace.json",
            "assets/contact/robotcam.json",
        ):
            self.assertTrue((DOCS / name).is_file())
            self.assertIn(name, PUBLIC)
        diagram = ET.parse(DOCS / "assets/architecture.svg")
        labels = " ".join(diagram.getroot().itertext())
        for term in ("ISAAC SIM", "MUJOCO", "GPT-6.3", "Recorded replay"):
            self.assertIn(term, labels)
        video = (DOCS / "assets/contact/cycle.mp4").read_bytes()
        self.assertEqual(video[4:8], b"ftyp")
        self.assertIn(b"mp4a", video)
        self.assertIn(b"avc1", video)
        self.assertLess(video.index(b"moov"), video.index(b"mdat"))
        preview = (DOCS / "assets/contact/loop.webp").read_bytes()
        self.assertIn(b"ANIM", preview[:64])
        self.assertIn(b"ANMF", preview)
