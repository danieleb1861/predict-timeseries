"""Replay COAST on saved validation and test predictions. See README for the array contract."""
import argparse
import json

import numpy as np


STEPS = (0.0005, 0.001, 0.002, 0.005, 0.01, 0.02)
ALPHA = 0.10


def feedback(n, horizon, stride):
    """At origin n, return the forecast indices and leads whose labels just arrived."""
    h = np.arange(horizon)
    m = n - (h + stride) // stride
    return m[m >= 0], h[m >= 0]


def mlpoly(predictions, y, stride, quantile=None):
    """Separate weights per lead. Use squared loss for points and pinball loss for bounds."""
    k, n_origins, horizon = predictions.shape
    regret = np.zeros((k, horizon))
    squares = np.zeros_like(regret)
    weights = np.full_like(regret, 1 / k)
    result = np.empty_like(y, dtype=float)
    for n in range(n_origins):
        if n:
            m, h = feedback(n, horizon, stride)
            f = result[m, h]
            obs = y[m, h]
            gradient = 2 * (f - obs) if quantile is None else (obs <= f).astype(float) - quantile
            r = gradient * (f - predictions[:, m, h])
            regret[:, h] += r
            squares[:, h] += r**2
            z = np.maximum(regret[:, h], 0) / np.maximum(squares[:, h], 1e-300)
            total = z.sum(axis=0)
            weights[:, h] = np.where(total > 0, z / np.where(total > 0, total, 1), 1 / k)
        result[n] = (weights * predictions[:, n]).sum(axis=0)
    return result


def track(point, y, initial, stride, steps):
    """Track both offsets for each candidate step, resetting at the split boundary."""
    g = np.asarray(steps)[:, None]
    lower, upper = np.repeat(initial[:, None], len(g), axis=1)
    lo = np.empty((len(g), *y.shape))
    hi = np.empty_like(lo)
    for n in range(len(y)):
        if n:
            m, h = feedback(n, y.shape[1], stride)
            lower[:, h] -= g * ((y[m, h] < lo[:, m, h]) - ALPHA / 2)
            upper[:, h] += g * ((y[m, h] > hi[:, m, h]) - ALPHA / 2)
        lo[:, n] = point[n] + lower
        hi[:, n] = point[n] + upper
    return lo, hi


def interval_score(y, lo, hi):
    return hi - lo + 2 / ALPHA * (np.maximum(lo - y, 0) + np.maximum(y - hi, 0))


def replay(p_val, y_val, p_test, y_test, stride=5, joint=False):
    """The first expert must be persistence. All arrays use physical per-unit values."""
    if not isinstance(stride, (int, np.integer)) or stride < 1:
        raise ValueError("stride must be a positive integer")
    for p, y in ((p_val, y_val), (p_test, y_test)):
        if y.ndim != 2 or p.ndim != 3 or p.shape[1:] != y.shape or not p.size:
            raise ValueError("Expected predictions (K,N,H) and targets (N,H)")
        if not (np.isfinite(p).all() and np.isfinite(y).all()):
            raise ValueError("Predictions and targets must be finite")
    if p_val.shape[::2] != p_test.shape[::2]:
        raise ValueError("Use the same experts and horizon on both splits")

    def pool(lo, hi):
        return (mlpoly(lo, y_test, stride, ALPHA / 2),
                mlpoly(hi, y_test, stride, 1 - ALPHA / 2))

    point_val = mlpoly(p_val, y_val, stride)
    point = mlpoly(p_test, y_test, stride)
    intervals = {}
    selected = []
    grids = []
    for i, (val, test) in enumerate([*zip(p_val, p_test), (point_val, point)]):
        initial = np.quantile(y_val - val, [ALPHA / 2, 1 - ALPHA / 2], axis=0)
        if i == 0:
            intervals["static"] = (test + initial[0], test + initial[1])
        lv, hv = track(val, y_val, initial, stride, STEPS)
        best = np.argmin([interval_score(y_val, l, u).mean() for l, u in zip(lv, hv)])
        if i == len(p_val):
            lo, hi = track(test, y_test, initial, stride, STEPS)
            intervals["tracked_point"] = (lo[best], hi[best])
            intervals["steps"] = pool(lo, hi)
        elif joint:
            lo, hi = track(test, y_test, initial, stride, STEPS)
            grids.append((lo, hi))
            selected.append((lo[best], hi[best]))
        else:
            lo, hi = track(test, y_test, initial, stride, [STEPS[best]])
            selected.append((lo[0], hi[0]))
    intervals["adaptive"] = selected[0]
    intervals["coast"] = pool(*(np.stack(a) for a in zip(*selected)))
    if joint:
        intervals["joint"] = pool(*(np.concatenate(a) for a in zip(*grids)))
    return point, intervals


def scores(point, intervals, y):
    if y.shape[1] < 2:
        raise ValueError("Ramp scoring requires at least two leads")
    ramp = np.abs(np.diff(y, axis=1)).max(axis=1)
    threshold = np.quantile(ramp, 0.9)
    steep = ramp > threshold
    valid = (ramp[:, None] >= threshold) & (np.abs(y) > 1e-4)
    out = {"RMSE": float(np.sqrt(np.mean((point - y)**2))),
           "steep_MAPE_pct": float(100 * np.mean(np.abs((point[valid] - y[valid]) / y[valid]))) if valid.any() else None}
    for key, (lo, hi) in intervals.items():
        covered = (lo <= y) & (y <= hi)
        out[key] = {"coverage": float(covered.mean()),
                    "steep_coverage": float(covered[steep].mean()) if steep.any() else None,
                    "steep_IS": float(interval_score(y, lo, hi)[steep].mean()) if steep.any() else None}
    return out


def demo(stride):
    """Synthetic smoke test. Forecast inputs use only the last two observed loads."""
    rng = np.random.default_rng(42)

    def split():
        x = 1 + np.cumsum(rng.normal(0, 0.005, 240 * stride + 30))
        origins = 1 + stride * np.arange(240)
        h = np.arange(1, 26)
        y = x[origins[:, None] + h]
        last = x[origins, None]
        slope = last - x[origins - 1, None]
        p = last + np.linspace(0, 0.2, 9)[:, None, None] * slope * h
        return p, y

    return (*split(), *split())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fold", nargs="?", help="Numeric NPZ file. Omit for a synthetic demo.")
    parser.add_argument("--stride", type=int, default=5)
    parser.add_argument("--joint", action="store_true", help="Also pool all expert/step pairs.")
    args = parser.parse_args()
    if args.stride < 1:
        parser.error("--stride must be positive")
    if args.fold:
        with np.load(args.fold, allow_pickle=False) as data:
            arrays = tuple(data[key] for key in ("p_val", "y_val", "p_test", "y_test"))
    else:
        arrays = demo(args.stride)
    forecast, bounds = replay(*arrays, stride=args.stride, joint=args.joint)
    print(json.dumps(scores(forecast, bounds, arrays[-1]), indent=2, allow_nan=False))
