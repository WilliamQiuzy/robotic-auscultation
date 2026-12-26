"""Transfer a reference bank of ToF range errors without target labels.

Inputs are registered radial ranges (mm), not optical Z. The bank is built
once from independent reference exposures. No target truth enters predict().
"""

import warnings

import numpy as np
from scipy.ndimage import median_filter
from scipy.spatial import cKDTree

SCALE = np.array([100.0, 0.4, 20.0, 8.0])
NEIGHBORS = 24


def features(depth, amplitude):
    """The common high frequency is the readout channel."""
    low, mid, high = depth
    valid = (np.isfinite(depth) & (depth > 0)).all(axis=0) & np.isfinite(amplitude) & (amplitude > 0)

    def contrast(other):
        return median_filter(np.where(valid, other - high, 0.0), size=5)

    features = np.stack(
        (high, np.log(np.maximum(1.0, amplitude)), contrast(low), contrast(mid)), axis=-1
    )
    return np.where(valid[..., None], features, 0.0), valid


class ReferenceBank:
    def __init__(self, scenes):
        feats = []
        errors = []
        for scene in scenes:
            fp, ok = features(scene.depth, scene.amplitude)
            valid = ok & np.isfinite(scene.reference) & (scene.reference > 0)
            feats.append(fp)
            errors.append(np.where(valid, scene.depth[2] - scene.reference, np.nan))
        self.fp = np.stack(feats)
        self.error = np.stack(errors)
        self.support = np.isfinite(self.error)
        if self.support.sum() < NEIGHBORS:
            raise ValueError("Insufficient calibration data")
        self.residuals = self.error[self.support]
        self.tree = cKDTree(self.fp[self.support] / SCALE)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="All-NaN slice encountered")
            self.pixel = np.nan_to_num(np.nanmedian(self.error, axis=0))
        self.shared = np.median(self.residuals)

    def predict(self, depth, amplitude):
        """Return additive errors to subtract. Every arm falls back to raw on invalid features."""
        query, valid = features(depth, amplitude)
        if query.shape != self.fp.shape[1:]:
            raise ValueError("The reference and query grids differ")
        dist, amp, low, mid = np.moveaxis(query - self.fp, -1, 0)

        def avg(weights, x):
            weights = np.where(self.support, weights, 0.0)
            denom = weights.sum(axis=0)
            return (weights * np.where(self.support, x, 0.0)).sum(axis=0) / np.maximum(denom, 1e-12)

        distance = (dist / 100) ** 2
        signal = (amp / 0.4) ** 2
        contrast = (low / 20) ** 2 + (mid / 8) ** 2
        weights = (1 + distance + signal + contrast) ** -2
        same = avg(weights, self.error)
        ref_range = avg(weights, self.fp[..., 0])
        index = np.argmin(np.where(self.support, abs(dist), np.inf), axis=0)
        near = np.take_along_axis(self.error, index[None], axis=0)[0]
        # Nearby observations on other rays reduce dependence on a single
        # scene. Query in chunks to bound scratch space on a dense frame.
        flat = query.reshape(-1, 4)
        pooled = np.zeros(len(flat))
        for offset in range(0, len(flat), 8192):
            chunk = flat[offset : offset + 8192]
            _, neighbors = self.tree.query(chunk / SCALE, k=NEIGHBORS, eps=0.2)
            pooled[offset : offset + len(chunk)] = np.median(self.residuals[neighbors], axis=1)
        pooled = pooled.reshape(valid.shape)
        supported = self.support.any(axis=0)
        trend = np.clip(avg(weights, low), -40.0, 40.0)
        unscaled = 0.5 * (same + pooled + trend)
        ratio = np.clip(depth[2] / np.maximum(ref_range, 1.0), 0.0, 1.5)

        def blend(prediction):
            return np.where(supported, prediction, pooled)

        predictions = {
            "raw": np.zeros_like(same),
            "shared": np.full_like(same, self.shared),
            "pixel": self.pixel,
            "half": 0.5 * self.pixel,
            "nearest": np.nan_to_num(near),
            "distance": avg(1 / (1 + (dist / 50) ** 2), self.error),
            "signal": avg((1 + distance + signal) ** -2, self.error),
            "weighted": same,
            "pooled": pooled,
            "no_local": blend((pooled + trend) * ratio**2),
            "no_pool": (same + trend) * ratio**2,
            "no_trend": blend(0.5 * (same + pooled) * ratio**2),
            "no_scale": blend(unscaled),
            "linear": blend(unscaled * ratio),
            "combined": blend(unscaled * ratio**2),
        }
        return {k: np.where(valid, v, 0.0) for k, v in predictions.items()}
