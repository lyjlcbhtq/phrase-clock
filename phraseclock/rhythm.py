# SPDX-License-Identifier: MPL-2.0
"""Phrase and syllable-interval timing rules fixed before official development evaluation."""

import numpy as np
from scipy import ndimage, signal

from .waves import RATE, resample, samples_out

# Each preset gives a duration exponent, phrase-final multiplier and pause multiplier.
PRESETS = {
    "even": (0.65, 1.0, 1.0),
    "even_tail": (0.65, 1.25, 1.0),
    "tail": (1.0, 1.30, 1.0),
    "long_tail": (1.25, 1.25, 1.15),
    "clear_tail": (0.65, 1.50, 1.25),
}


def landmarks(x):
    y = resample(x, RATE, 12000)
    count = int(np.ceil(len(y) / 120))
    framed = np.pad(y, (0, count * 120 - len(y)))
    speech = signal.sosfilt(
        signal.butter(3, [220, 2900], btype="bandpass", fs=12000, output="sos"), framed
    )
    envelope = np.mean(speech.reshape(-1, 120) ** 2, axis=1)
    total = np.mean(framed.reshape(-1, 120) ** 2, axis=1)
    dbenv = 10 * np.log10(ndimage.gaussian_filter1d(envelope, 2.0) + 1e-13)
    db = 10 * np.log10(ndimage.gaussian_filter1d(total, 1.0) + 1e-13)
    high = np.percentile(dbenv, 90)
    peaks = signal.find_peaks(dbenv, distance=12, height=max(-68, high - 25), prominence=2.8)[0]
    candidates = []
    for a, b in zip(peaks[:-1], peaks[1:]):
        trough = a + int(np.argmin(dbenv[a : b + 1]))
        candidates.append((trough * 480 + 240, 1))
    quiet = db < max(-64, np.percentile(db, 90) - 33)
    groups, ngroups = ndimage.label(quiet)
    gaps = []
    for label in range(1, ngroups + 1):
        lo, hi = np.flatnonzero(groups == label)[[0, -1]]
        start, stop = int(lo * 480), min(len(x), int((hi + 1) * 480))
        exterior = start == 0 or stop == len(x)
        if stop - start < RATE * (0.060 if exterior else 0.115):
            continue
        gaps.append((start, stop, exterior))
        candidates.extend([(start, 2), (stop, 2)])
    # Gap ends take precedence over a nearby, less certain trough.
    chosen = [0, len(x)]
    for position, _ in sorted(candidates, key=lambda item: (-item[1], item[0])):
        if min(abs(position - v) for v in chosen) >= 0.055 * RATE:
            chosen.append(position)
    boundaries = np.asarray(sorted(chosen), dtype=np.int64)
    mid = (boundaries[:-1] + boundaries[1:]) / 2
    kinds = np.zeros(len(mid), dtype=np.int8)
    for a, b, exterior in gaps:
        kinds[(mid >= a) & (mid <= b)] = 2 if exterior else 1
    return boundaries, kinds


def schedule(x, preset):
    n, target = len(x), samples_out(len(x))
    if preset in ("uniform_r3", "uniform_r2"):
        return np.array([0, n]), np.array([0, target])
    exponent, final_gain, gap_gain = PRESETS[preset]
    starts, kinds = landmarks(x)
    lengths = np.diff(starts).astype(float)
    spoken = kinds == 0
    if len(lengths) < 2 or not np.any(spoken):
        return np.array([0, n]), np.array([0, target])
    unit = np.median(lengths[spoken])
    weights = unit * (lengths / unit) ** exponent
    finals = spoken & np.r_[kinds[1:] != 0, True]
    weights[finals] *= final_gain
    weights[kinds == 1] = lengths[kinds == 1] * gap_gain
    weights[kinds == 2] = 0.0
    caps = np.where(kinds == 2, 0.0, 1.7 * lengths)
    extra = target - n
    if np.sum(caps) < extra:
        return np.array([0, n]), np.array([0, target])
    lower, upper = 0.0, 1.0
    while np.sum(np.minimum(caps, upper * weights)) < extra:
        upper *= 2
    for _ in range(36):
        center = (lower + upper) / 2
        if np.sum(np.minimum(caps, center * weights)) < extra:
            lower = center
        else:
            upper = center
    dest = np.rint(np.r_[0, np.cumsum(lengths + np.minimum(caps, upper * weights))]).astype(np.int64)
    dest[-1] = target
    return starts, dest
