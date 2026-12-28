"""Infer patch geometry from brightness, known light plane and measured pose."""

import numpy as np

from demo.contact.depth import ORIGIN

from .rig import CENTER, COLUMNS, LIGHT, program, rays


def extract(frame, image):
    if image is None:
        return np.empty((0, 3))
    a = image.astype(float)
    peak = a.argmax(axis=0)
    idx = np.arange(len(peak))
    weights = np.maximum(a - 22, 0.0) * (abs(np.arange(len(a))[:, None] - peak) <= 3)
    support = weights.sum(axis=0)
    ok = (
        (a[peak, idx] > 55)
        & (support > 1.4 * weights[peak, idx])
        & (peak > 1)
        & (peak < len(a) - 2)
    )
    v = program(frame)[1] @ weights[:, ok] / support[ok]
    return rays(np.column_stack([COLUMNS[ok], v]))


def points(frame, image, angle_error=0.0):
    direction = extract(frame, image)
    k = np.tan(program(frame)[0] + angle_error)
    z = LIGHT[2] - k * LIGHT[0]
    d = (z + k * CENTER[0] - CENTER[2]) / (direction[:, 2] - k * direction[:, 0])
    xyz = CENTER + direction * d[:, None]
    return xyz[(abs(xyz[:, 0]) < 0.015) & (np.max(abs(xyz[:, 1:]), axis=1) < 0.044)]


def design(yz):
    y, z = (yz / 0.03).T
    return np.column_stack([np.ones(len(y)), y, z, y * y, z * z, y * z])


def fit(xyz, offsets):
    a = np.column_stack((design(xyz[:, 1:]), offsets))
    x = xyz[:, 0]
    keep = np.ones(len(x), bool)
    for _ in range(3):
        if keep.sum() < 95 or np.linalg.cond(a[keep]) > 30:
            return None
        coeff = np.linalg.lstsq(a[keep], x[keep], rcond=None)[0]
        keep = abs(a @ coeff - x) < 0.0008
    if keep.sum() < 0.7 * len(x):
        return None
    return coeff[:6]


def reference_angle(frame, image, obs):
    direction = extract(frame, image)
    rotation = obs.pad.xmat.reshape(3, 3)
    origin = (ORIGIN - obs.pad.xpos) @ rotation
    vec = direction @ rotation
    distance = (-0.045 - origin[2]) / vec[:, 2]
    radius = np.linalg.norm(origin[:2] + distance[:, None] * vec[:, :2], axis=1)
    rel = CENTER + distance[:, None] * direction - LIGHT
    delta = np.arctan2(rel[:, 2], rel[:, 0]) - program(frame)[0]
    good = (radius < 0.024) & (abs(delta) < 0.005)
    if good.sum() < 6:
        return None
    return float(np.median(delta[good]))
