"""Post-hoc angular diagnostics. These estimates never reach a predictor."""

import numpy as np
from scipy.ndimage import maximum_filter, median_filter, minimum_filter


def tiles(image):
    """40 pixel square tiles on a 20 pixel stride."""
    windows = np.lib.stride_tricks.sliding_window_view(image, (40, 40))
    return windows[::20, ::20].reshape(-1, 1600)


def focal_profile(scenes):
    """Approximate focal length from the flattest stereo surfaces in S3.

    For a plane, the reciprocal optical depth is affine in image coordinates.
    Use relative RMS to avoid preferring nearer or farther calibration planes.
    """
    height, width = scenes[0].reference.shape
    y, x = np.indices((height, width))
    u, v = tiles(x - (width - 1) / 2), tiles(y - (height - 1) / 2)
    design = np.stack([u, v, np.ones_like(u)], axis=-1)
    pinv = np.linalg.pinv(design)
    target = np.stack([tiles(scene.reference) for scene in scenes])
    valid = (np.isfinite(target) & (target > 0)).all(axis=-1)
    profile = []
    for focal in range(160, 481, 20):
        inv = np.sqrt(1 + (u * u + v * v) / focal**2) / np.where(target > 0, target, 1)
        predicted = (design @ (pinv @ inv[..., None]))[..., 0]
        rms = np.sqrt(np.mean((predicted / inv - 1) ** 2, axis=-1))
        profile.append((focal, float(np.quantile(rms[valid], 0.1))))
    return profile


def incidence(reference, focal):
    """Unsigned angle from the viewing ray to a local reference surface normal."""
    height, width = reference.shape
    y, x = np.indices(reference.shape)
    rays = np.stack(
        [x - (width - 1) / 2, y - (height - 1) / 2, np.full_like(x, focal, dtype=float)], axis=-1
    )
    rays /= np.linalg.norm(rays, axis=-1, keepdims=True)
    smooth = median_filter(reference, size=3)
    xyz = rays * smooth[..., None]

    def tangent(axis):
        return np.roll(xyz, -3, axis) - np.roll(xyz, 3, axis)

    n = np.cross(tangent(1), tangent(0))
    length = np.linalg.norm(n, axis=-1)
    cosine = abs(np.sum(n * rays, axis=-1)) / np.maximum(1e-12, length)
    angle = np.degrees(np.arccos(np.clip(cosine, 0, 1)))
    low = minimum_filter(reference, 9, mode="constant", cval=0.0)
    span = maximum_filter(reference, 9) - low
    valid = (low > 0) & (length > 0) & (span < 0.1 * reference)
    return np.where(valid, angle, np.nan)
