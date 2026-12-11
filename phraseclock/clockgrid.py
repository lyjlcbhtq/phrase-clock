# SPDX-License-Identifier: MPL-2.0
"""Anonymous corpus timing quantiles, calculated only from verified official pairs."""

import hashlib
import json
from pathlib import Path

import numpy as np

from .rhythm import landmarks
from .waves import RATE, samples_out

PRESETS = {
    "clock_half": (False, 0.5),
    "clock_full": (False, 1.0),
    "group_threequarters": (True, 0.75),
    "group_full": (True, 1.0),
}
KNOTS = np.arange(1, 10) / 10


def group(x):
    _, kinds = landmarks(x)
    return ("short" if len(x) / RATE < 2.4 else "long") + (
        "_gap" if np.any(kinds == 1) else "_continuous"
    )


def warp(x, preset, grid):
    grouped, scale = PRESETS[preset]
    row = np.asarray(
        grid["groups"].get(group(x), grid["population"]) if grouped else grid["population"]
    )
    fraction = KNOTS + scale * (row - KNOTS)
    before = np.rint(np.r_[0, KNOTS, 1] * len(x)).astype(np.int64)
    after = np.rint(np.r_[0, fraction, 1] * samples_out(len(x))).astype(np.int64)
    if np.any(np.diff(after) <= 0):
        raise ValueError("The official aggregate time grid is not increasing.")
    return before, after


def load(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def fingerprint(grid):
    canonical = json.dumps(grid, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canonical.encode("ascii")).hexdigest()
