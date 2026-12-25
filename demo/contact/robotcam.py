"""Adapt the archived static RobotCam to the seated study's coordinate system."""

import json
from dataclasses import dataclass

import numpy as np

from sim.ausc_policy.approved_camera import (
    CAMERA_FILE,
    CAMERA_SHA256,
    load_approved_camera,
)

from .simulate import TARGET

WIDTH, HEIGHT = 640, 360


@dataclass(frozen=True)
class RobotCam:
    k: np.ndarray
    world_from_optical: np.ndarray

    @classmethod
    def for_study(cls):
        cfg = load_approved_camera(CAMERA_FILE.read_bytes())
        intr = cfg["intrinsics"]
        k = np.array([[intr["fx"], 0, intr["cx"]], [0, intr["fy"], intr["cy"]], [0, 0, 1.0]])
        k = np.diag([WIDTH / intr["width"], HEIGHT / intr["height"], 1]) @ k
        # Isaac looks along +Y. This bench faces +X. Preserve the archived framing
        # of a left-side point, without assigning an anatomical label to this site.
        framing = next(p for p in cfg["projected_targets"] if p["name"] == "L3")
        pose = np.array(cfg["world_from_optical"])
        pose[:3, :3] = np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]]) @ pose[:3, :3]
        pose[:3, 3] = TARGET - pose[:3, :3] @ framing["optical_xyz_m"]
        return cls(k, pose)

    @property
    def world_from_camera(self):
        # Blender and MuJoCo both look along local -Z with local +Y up.
        return self.world_from_optical @ np.diag([1, -1, -1, 1])

    def project(self, points):
        pose = self.world_from_optical
        camera = (np.asarray(points) - pose[:3, 3]) @ pose[:3, :3]
        if np.any(camera[..., 2] <= 0):
            raise ValueError("Points must lie in front of RobotCam")
        pixels = camera @ self.k.T
        return pixels[..., :2] / pixels[..., 2:], camera[..., 2]

    def rays(self, uv):
        return (np.asarray(uv) - self.k[:2, 2]) / np.diag(self.k)[:2]

    @staticmethod
    def optical_z(depth):
        # Cycles perspective Depth already measures camera-space Z. Dividing by
        # ray length a second time breaks the off-axis scene intersection checks.
        if depth.shape != (HEIGHT, WIDTH):
            raise ValueError("Unexpected camera resolution")
        return np.where(np.isfinite(depth) & (depth > 0) & (depth < 10), depth, np.nan).astype(
            np.float32
        )

    def save(self, path):
        path.write_text(
            json.dumps(
                {
                    "source": str(CAMERA_FILE.name),
                    "source_sha256": CAMERA_SHA256,
                    "width": WIDTH,
                    "height": HEIGHT,
                    "K": self.k.tolist(),
                    "world_from_optical": self.world_from_optical.tolist(),
                    "axes": "right, down, forward",
                    "depth": "optical Z, metres",
                    "pixel_centres": "column + 0.5, row + 0.5",
                    "registration": "Isaac axes rotated -90 degrees about Z. Translation adapted to the seated study using L3 framing.",
                },
                indent=2,
            )
            + "\n"
        )


def validate_depth(depth, metadata):
    """Compare rendered pixels with independent first intersections in the same scene."""
    z = RobotCam.optical_z(depth)
    x, y = metadata["uv"]
    if not (0 <= x < WIDTH and 0 <= y < HEIGHT):
        raise ValueError("Site left the RobotCam frame")
    u, v = int(x), int(y)
    checks = [*metadata["checks"], [u, v, metadata["hit_z_m"]]]
    if len(checks) != 25:
        raise ValueError("Missing RobotCam checks")
    errors = []
    for x, y, expected in checks:
        if not (0 <= x < WIDTH and 0 <= y < HEIGHT):
            raise ValueError("Probe outside the RobotCam frame")
        actual = z[y, x]
        if expected is None or not np.isfinite([expected, actual]).all():
            raise ValueError("Invalid depth at a validation pixel")
        errors.append(float(abs(actual - expected)))
    if max(errors) > 0.001:
        raise ValueError(f"Camera mismatch at probe pixel, error {max(errors) * 1000:.3f} mm")
    return z, float(z[v, u]), errors
