"""Four-channel, single-event SRP. No map, source label or previous heading."""

import math
from functools import lru_cache

import numpy as np

RATE = 16000
N = 2048
UP = 8
I, J = np.triu_indices(4, 1)


def delays(mics, azimuth, projection, radius):
    """Exact spherical travel-time differences, in oversampled time bins."""
    xy = np.asarray(mics, dtype=float)[:, :2].copy()
    xy -= xy.mean(axis=0)
    x, y = np.cos(azimuth) * projection, np.sin(azimuth) * projection
    d = np.sqrt(radius**2 + (xy**2).sum(axis=1)[:, None] - 2 * radius * (xy[:, 0, None] * x + xy[:, 1, None] * y))
    return (d[I] - d[J]) * (RATE * UP / 343.0)


@lru_cache(maxsize=4)
def grid(mics):
    az, p, r = np.meshgrid(np.deg2rad(np.arange(-180, 180)), np.arange(0.35, 1.001, 0.05), [1.3, 2.0, 3.5, 8.0], indexing="ij")
    lag = delays(mics, az.ravel(), p.ravel(), r.ravel())
    ix = np.floor(lag).astype(int)
    return ix, lag - ix


def measure(block, mics, yaw):
    if len(mics) != 4 or len(block) < N or block.shape[1:] != (4,) or not np.isfinite(block).all():
        raise ValueError("Expected continuous 4-mic audio")
    if not np.allclose(np.asarray(mics)[:, 2], mics[0][2]):
        raise ValueError("Expected a planar horizontal array")
    frames = np.lib.stride_tricks.sliding_window_view(block, N, axis=0)[::512]
    spec = np.fft.rfft(frames * np.hanning(N), axis=-1)
    freq = np.fft.rfftfreq(N, 1 / RATE)
    band = (freq >= 300) & (freq <= 4000)
    cross = spec[:, I] * spec[:, J].conj()
    amp = abs(cross)
    if np.max(amp[:, :, band]) == 0:
        raise ValueError("Silent detector event")
    # Soft PHAT floor from each pair's own time-frequency distribution.
    floor = np.median(amp[:, :, band], axis=(0, 2))[None, :, None]
    phase = cross / np.maximum(amp + floor, 1e-24)
    gcc = np.fft.irfft(phase.mean(axis=0) * band, n=N * UP)
    ix, frac = grid(tuple(map(tuple, mics)))
    pairs = np.arange(6)[:, None]
    response = (gcc[pairs, ix] * (1 - frac) + gcc[pairs, ix + 1] * frac).sum(axis=0)
    curve = response.reshape(360, -1).max(axis=1)
    if not np.isfinite(curve).all() or np.ptp(curve) < 1e-12:
        raise ValueError("No directional support")
    j = int(curve.argmax())
    left, mid, right = curve[j - 1], curve[j], curve[(j + 1) % 360]
    correction = (right - left) * 0.5 / max(2 * mid - right - left, 1e-12)
    return math.remainder(yaw + math.radians(j - 180 + correction), math.tau)
