# SPDX-License-Identifier: MPL-2.0
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from .rhythm import schedule
from . import clockgrid, pulses
from .waves import RATE, read, samples_out, write

ROOT = Path(__file__).resolve().parents[1]


def executable():
    override = os.environ.get("PHRASECLOCK_RUBBERBAND")
    if override:
        return override
    if os.name == "nt":
        return str(ROOT / ".work/renderer/rubberband.exe")
    return "rubberband"


def version():
    result = subprocess.run(
        [executable(), "--version"],
        capture_output=True,
        timeout=12,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    if (
        result.returncode
        or (result.stdout + result.stderr).decode("ascii", "replace").strip() != "4.0.0"
    ):
        raise ValueError("This release requires the pinned Rubber Band 4.0.0 CLI.")
    return "4.0.0"


def edge_mix(y, x):
    """Anchor the native onset/release, with a raised cosine into the rendered interval."""
    n = min(int(0.024 * RATE), len(x) // 4, len(y) // 4)
    if n < 2:
        return y
    native = min(320, n // 3)
    ramp = np.ones(n)
    ramp[:native] = 0
    ramp[native:] = (1 - np.cos(np.linspace(0, np.pi, n - native))) / 2
    y[:n] = (1 - ramp) * x[:n] + ramp * y[:n]
    y[-n:] = (1 - ramp[::-1]) * x[-n:] + ramp[::-1] * y[-n:]
    return y


def render(x, preset, scratch, grid=None):
    wanted = samples_out(len(x))
    if preset in pulses.PRESETS:
        if grid is None:
            raise ValueError("An official aggregate timing grid is required.")
        return pulses.resynthesize(x, preset, grid)
    if len(x) < 512:
        return np.interp(np.linspace(0, len(x) - 1, wanted), np.arange(len(x)), x)
    if preset in clockgrid.PRESETS:
        if grid is None:
            raise ValueError("An official aggregate timing grid is required.")
        before, after = clockgrid.warp(x, preset, grid)
    else:
        before, after = schedule(x, preset)
    scratch = Path(scratch)
    scratch.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="work-", dir=scratch) as folder:
        path = Path(folder)
        (path / "input.wav").write_bytes(write(x))
        args = [
            executable(),
            "--quiet",
            "--fast" if preset == "uniform_r2" else "--fine",
            "--time",
            "1.7",
        ]
        if len(before) > 2:
            # Only interior sample pairs constrain placement. The total duration is specified separately.
            lines = "".join(f"{int(a)} {int(b)}\n" for a, b in zip(before[1:-1], after[1:-1]))
            (path / "map.txt").write_text(lines, encoding="ascii")
            args.extend(["--timemap", "map.txt"])
        args.extend(["input.wav", "output.wav"])
        result = subprocess.run(
            args,
            cwd=path,
            capture_output=True,
            timeout=45,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if result.returncode:
            raise RuntimeError("Local offline renderer returned an error.")
        y, rate = read((path / "output.wav").read_bytes())
    if rate != RATE or abs(len(y) - wanted) > 2:
        raise RuntimeError("Local renderer did not meet the output frame contract.")
    if len(y) != wanted:
        # Some platform builds round half a sample differently. Correct only this sub-frame discrepancy.
        y = np.interp(np.linspace(0, len(y) - 1, wanted), np.arange(len(y)), y)
    y = edge_mix(y, x)
    return y
