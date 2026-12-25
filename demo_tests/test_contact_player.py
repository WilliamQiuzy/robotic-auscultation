"""Check the public simulation bundle without licensed geometry or optional dependencies."""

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

    def test_public_and_loopback_assets(self):
        for name in (
            "contact.js",
            "contact.css",
            "assets/architecture.svg",
            "assets/contact/cover.jpg",
            "assets/contact/cycle.mp4",
            "assets/contact/trace.json",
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
