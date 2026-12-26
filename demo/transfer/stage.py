"""Matched translation-stage displacements, with a material-specific origin."""

import numpy as np

from .sources import MATERIALS, MHZ, PERIOD, PILOT, stage

RANGES = np.arange(650, 1151, 10)
BINS = 120 + (RANGES - 600) * 5 // 2
ANCHOR = 870  # 900 mm on the authors' plot axis
OFFSETS = (0, 50, 100)
BANDS = ((650, 800), (800, 1000), (1000, 1160))


def samples(values, index):
    """Five-bin median around each position. Do not wrap missing edge bins."""
    ticks = np.atleast_1d(index)[:, None] + np.arange(-2, 3)
    measured = values[:, ticks.clip(0, values.shape[1] - 1)]
    measured[:, (ticks < 0) | (ticks >= values.shape[1])] = np.nan
    # Require three valid readings. Take a real median also for even counts.
    n = np.isfinite(measured).sum(-1)
    ordered = np.sort(measured, axis=-1)

    def pick(i):
        return np.take_along_axis(ordered, i[..., None], axis=2)[..., 0]

    return np.where(n >= 3, (pick(n // 2) + pick(np.maximum(0, n - 1) // 2)) / 2, np.nan)


def principal(x):
    period = PERIOD[:, None]
    return (x + period / 2) % period - period / 2


def residual(curve, gap):
    shift = int(2.5 * gap)
    return principal(samples(curve, BINS - shift) - samples(curve, ANCHOR - shift) - (RANGES - 900))


def lookup(tool, target):
    """Use only observed range to index a reference sweep, with endpoint clamping."""
    idx = np.arange(20, 1681, 25)
    observed = samples(tool, idx)
    measured = samples(target, BINS)
    origin = samples(target, ANCHOR)
    result = []
    for f in range(3):
        # A constant offset in the reference axis cancels in the difference.
        valid = np.isfinite(observed[f])
        axis = observed[f, valid]
        bias = axis - 0.4 * idx[valid]
        order = np.argsort(axis)

        knots = (axis[order], bias[order])
        result.append(np.interp(measured[f], *knots) - np.interp(origin[f], *knots))
    return np.array(result)


def evaluate(curves, material, gap):
    tool = curves["alumi00"]
    known = residual(tool, gap)
    rows = []
    for pose in range(13):
        target = curves[f"{material}{pose:02}"]
        measured = residual(target, 0)
        table = lookup(tool, target)
        raw = principal(samples(target, BINS) - samples(tool, BINS - gap * 5 // 2) - gap)
        for i, freq in enumerate(MHZ):
            ok = np.isfinite(known[i] + measured[i]) & (RANGES != 900)
            for lo, hi in BANDS:
                use = ok & (RANGES >= lo) & (RANGES < hi)
                n = int(use.sum())
                record = {
                    "material": material,
                    "pose": pose,
                    "gap": gap,
                    "mhz": int(freq),
                    "start": lo,
                    "n": n,
                }
                if n:
                    x, y = measured[i, use], known[i, use]
                    record.update(
                        raw_mm=float(np.mean(abs(x))),
                        lookup_mm=float(np.mean(abs(x - table[i, use]))),
                        half_mm=float(np.mean(abs(x - 0.5 * y))),
                        full_mm=float(np.mean(abs(x - y))),
                        uncentered_mm=float(np.median(raw[i, use])),
                    )
                rows.append(record)
    return rows


def material_means(records, **filters):
    """Weight positions equally inside each material. Never use bins as subjects."""
    result = {}
    for row in records:
        if row["n"] and all(row[k] == v for k, v in filters.items()):
            result.setdefault(row["material"], []).append(row)
    return {
        material: {
            k: float(np.average([r[k] for r in rows], weights=[r["n"] for r in rows]))
            for k in ("raw_mm", "half_mm", "full_mm", "lookup_mm")
        }
        for material, rows in result.items()
    }


def overview(records, **filters):
    values = material_means(records, **filters)
    if not values:
        raise ValueError("No valid observations")
    diff = np.array([r["raw_mm"] - r["full_mm"] for r in values.values()])
    return dict(
        materials=len(values),
        wins=int((diff > 0).sum()),
        **{
            k: float(np.mean([r[k] for r in values.values()]))
            for k in ("raw_mm", "half_mm", "full_mm", "lookup_mm")
        },
    )


def run(folder, pilot):
    materials = PILOT if pilot else tuple(m for m in MATERIALS if m not in PILOT)
    curves = stage(folder, set(materials) | {"alumi"})
    return [row for m in materials for gap in OFFSETS for row in evaluate(curves, m, gap)]
