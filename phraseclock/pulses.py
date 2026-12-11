# SPDX-License-Identifier: MPL-2.0
"""Classical time-domain resynthesis of the source recording's own pitch pulses."""

from pathlib import Path
import sys

import numpy as np
from scipy.ndimage import gaussian_filter1d

from . import clockgrid
from .waves import RATE, samples_out

PRESETS = ("pulse_clock", "pulse_articulation")


def parselmouth_api():
    try:
        import parselmouth
    except ModuleNotFoundError:
        local = Path(__file__).resolve().parents[1] / ".work/praat-deps"
        if not local.is_dir():
            raise
        sys.path.insert(0, str(local))
        import parselmouth
    if parselmouth.__version__ != "0.4.7":
        raise ValueError("The study requires praat-parselmouth 0.4.7.")
    return parselmouth


def stretch_curve(x, grid, articulate):
    before, after = clockgrid.warp(x, "group_full", grid)
    centers = np.arange(0, len(x), 480, dtype=float)
    if centers[-1] != len(x):
        centers = np.r_[centers, len(x)]
    mid = (centers[1:] + centers[:-1]) * 0.5
    target_rates = np.diff(after) / np.diff(before)
    block = np.clip(np.searchsorted(before[1:], mid), 0, len(target_rates) - 1)
    rates = target_rates[block].copy()
    if articulate and len(mid) >= 8:
        from .validation import describe

        shape = describe(x)
        frame = np.clip(np.rint(mid / 480).astype(int), 0, len(shape.level) - 1)
        voiced = np.clip((shape.confidence[frame] - 0.55) / 0.35, 0, 1)
        onset_protection = np.maximum(0, np.gradient(shape.level))[frame]
        weight = np.clip(0.74 + 0.37 * voiced - 1.65 * onset_protection, 0.36, 1.18)
        weight = gaussian_filter1d(weight, 1.0)
        for index, rate in enumerate(target_rates):
            inside = block == index
            if np.any(inside):
                average = np.average(weight[inside], weights=np.diff(centers)[inside])
                rates[inside] = 1 + (rate - 1) * weight[inside] / average
    knots = np.r_[0.0, mid, len(x)]
    factors = np.r_[rates[0], rates, rates[-1]]
    area = np.trapezoid(factors, knots)
    return knots / RATE, factors * (samples_out(len(x)) / area)


def resynthesize(x, preset, grid):
    from .render import edge_mix

    pm = parselmouth_api()
    praat = pm.praat
    if len(x) < 2400 or np.max(np.abs(x)) < 1e-8:
        return edge_mix(np.interp(np.linspace(0, len(x)-1, samples_out(len(x))), np.arange(len(x)), x), x)
    # Praat chooses offsets in unvoiced intervals. Reinitialize before each
    # utterance so reordering files or changing worker counts has no effect.
    praat.run("seed = random_initializeWithSeedUnsafelyButPredictably (431299)")
    native = pm.Sound(x, sampling_frequency=RATE)
    manipulation = praat.call(native, "To Manipulation", 0.01, 62.0, 520.0)
    tier = praat.call(manipulation, "Extract duration tier")
    times, factors = stretch_curve(x, grid, preset == "pulse_articulation")
    for time, factor in zip(times, factors):
        praat.call(tier, "Add point", float(time), float(factor))
    praat.call([tier, manipulation], "Replace duration tier")
    output = praat.call(manipulation, "Get resynthesis (overlap-add)")
    y = np.asarray(output.values[0]).copy()
    wanted = samples_out(len(x))
    if abs(len(y) - wanted) > 2:
        raise ValueError("Unexpected duration in pitch-synchronous synthesis.")
    if len(y) != wanted:
        y = np.interp(np.linspace(0, len(y)-1, wanted), np.arange(len(y)), y)
    # Overlapping voiced windows can overshoot the native recording. Attenuate
    # the whole rendered utterance only when needed, before restoring its edges.
    peak = float(np.max(np.abs(y)))
    pcm_headroom = 32765 / 32768
    if peak > pcm_headroom:
        y *= pcm_headroom / peak
    return edge_mix(y, x)
