# SPDX-License-Identifier: MPL-2.0
"""Model-free acoustic measurements for official little-endian PCM and generated test signals."""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from numba import njit
from scipy import fft, ndimage, signal
from numpy.lib.stride_tricks import sliding_window_view

from .waves import RATE, resample


@dataclass
class Description:
    shape: np.ndarray
    level: np.ndarray
    active: np.ndarray
    pitch: np.ndarray
    confidence: np.ndarray
    onsets: np.ndarray
    seconds: float


@lru_cache(maxsize=1)
def filterbank():
    freqs = np.linspace(0, 8000, 257)
    edges = 700 * np.expm1(np.linspace(np.log1p(85 / 700), np.log1p(7400 / 700), 26))
    up = (freqs - edges[:-2, None]) / (edges[1:-1, None] - edges[:-2, None])
    down = (edges[2:, None] - freqs) / (edges[2:, None] - edges[1:-1, None])
    return np.maximum(0, np.minimum(up, down))


def frames(y, width):
    return sliding_window_view(np.pad(y, (width // 2, width // 2)), width)[::160]


def frequency(y):
    frame = frames(y, 800)
    frame = frame - np.mean(frame, axis=1, keepdims=True)
    transformed = fft.rfft(frame, 1600, axis=1)
    corr = fft.irfft(abs(transformed) ** 2, 1600, axis=1)[:, :243]
    cumulative = np.c_[np.zeros(len(frame)), np.cumsum(frame**2, axis=1)]
    lags = np.arange(243)
    denom = np.sqrt(
        np.maximum(1e-20, cumulative[:, 800 - lags] * (cumulative[:, -1:] - cumulative[:, lags]))
    )
    normalized = np.clip(corr / denom, -1, 1)
    region = normalized[:, 38:241]
    peaks = (region >= normalized[:, 37:240]) & (region > normalized[:, 39:242])
    strong = peaks & (region >= np.maximum(0.62, 0.91 * np.max(region, axis=1, keepdims=True)))
    lag = 38 + np.where(strong.any(axis=1), np.argmax(strong, axis=1), np.argmax(region, axis=1))
    idx = np.arange(len(lag))
    left, center, right = normalized[idx, lag - 1], normalized[idx, lag], normalized[idx, lag + 1]
    bottom = left - 2 * center + right
    fraction = np.divide(
        0.5 * (left - right), bottom, out=np.zeros_like(center), where=abs(bottom) > 1e-7
    )
    return 16000 / (lag + np.clip(fraction, -0.5, 0.5)), center


def describe(x):
    y = resample(x, RATE, 16000)
    frame = frames(y, 400)
    spectrum = abs(fft.rfft(frame * np.hanning(400), 512, axis=1)) ** 2
    mel = np.log(np.maximum(1e-8, spectrum @ filterbank().T))
    centered = mel - mel.mean(axis=1, keepdims=True)
    shape = centered / np.maximum(1e-9, np.linalg.norm(centered, axis=1, keepdims=True))
    loud = 10 * np.log10(np.mean(frame**2, axis=1) + 1e-13)
    high = np.percentile(loud, 90)
    floor = max(-75, high - 35)
    level = np.clip((loud - floor) / max(high - floor, 2), 0, 1)
    pitch, confidence = frequency(y)
    highbands = ndimage.gaussian_filter1d(np.mean(mel[:, -7:], axis=1), 0.9)
    rise = np.r_[0, np.diff(highbands)]
    events = signal.find_peaks(
        rise, distance=8, prominence=0.40, height=max(0.25, np.percentile(rise, 75))
    )[0]
    indexes = np.arange(len(frame))
    active = (level > 0.22) & (indexes >= 4) & (indexes <= len(frame) - 5)
    return Description(shape, level, active, pitch, confidence, events, len(x) / RATE)


@njit(cache=True)
def path(cost):
    n, m = cost.shape
    score = np.full((n + 1, m + 1), 1e20)
    score[0, 0] = 0
    steps = np.zeros((n, m), np.int8)
    band = max(20, int(0.42 * m))
    for i in range(n):
        expected = int(round(i * (m - 1) / max(1, n - 1)))
        for j in range(max(0, expected - band), min(m, expected + band + 1)):
            diag = score[i, j]
            up = score[i, j + 1] + 0.025
            left = score[i + 1, j] + 0.025
            if diag <= up and diag <= left:
                score[i + 1, j + 1] = diag + cost[i, j]
            elif up < left:
                score[i + 1, j + 1] = up + cost[i, j]
                steps[i, j] = 1
            else:
                score[i + 1, j + 1] = left + cost[i, j]
                steps[i, j] = 2
    total = np.zeros(n)
    counts = np.zeros(n)
    i, j = n - 1, m - 1
    while i >= 0 and j >= 0:
        total[i] += j
        counts[i] += 1
        s = steps[i, j]
        if s != 2:
            i -= 1
        if s != 1:
            j -= 1
    return total / np.maximum(counts, 1)


def matched(a, b):
    cost = np.clip(1 - a.shape @ b.shape.T, 0, 2) + 0.17 * abs(a.level[:, None] - b.level[None, :])
    return path(cost)


def measures(original, output, reference_fractions):
    mapped = matched(original, output)
    which = np.clip(np.rint(mapped).astype(int), 0, len(output.level) - 1)
    valid = original.active
    errors = abs(mapped * 0.01 / output.seconds - reference_fractions)
    voiced = valid & (original.confidence > 0.74)
    preserved = voiced & (output.confidence[which] > 0.65)
    shape = np.sum(original.shape * output.shape[which], axis=1)
    event_indices = original.onsets[valid[original.onsets]]
    event_kept = None
    if len(event_indices):
        if len(output.onsets):
            near = np.min(abs(mapped[event_indices, None] - output.onsets[None, :]), axis=1)
            event_kept = float(np.mean(near <= 4.5))
        else:
            event_kept = 0.0
    return {
        "mean_absolute_fractional_timing_error": float(np.mean(errors[valid])) if valid.any() else None,
        "median_timing_error_ms": float(np.median(errors[valid]) * output.seconds * 1000)
        if valid.any()
        else None,
        "mean_filterbank_shape_cosine": float(np.mean(shape[valid])) if valid.any() else None,
        "median_pitch_difference_cents": float(
            np.median(abs(1200 * np.log2(output.pitch[which[preserved]] / original.pitch[preserved])))
        )
        if preserved.any()
        else None,
        "strong_periodicity_retained": float(np.sum(preserved) / np.sum(voiced))
        if voiced.any()
        else None,
        "high_band_rise_retention": event_kept,
    }
