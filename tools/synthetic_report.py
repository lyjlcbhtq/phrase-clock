# SPDX-License-Identifier: MPL-2.0
"""Compare the frozen entry and two reference engines on known, generated non-speech inputs."""

import argparse
import json
from pathlib import Path
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]
from test_phraseclock import crossing_hz, decode_motifs, musical_fixture
from phraseclock.clockgrid import fingerprint, load
from phraseclock.render import render
from phraseclock.waves import RATE, samples_out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--grid", required=True, type=Path)
    p.add_argument("--report", required=True, type=Path)
    args = p.parse_args()
    config = json.loads((ROOT / "release.json").read_text(encoding="utf8"))
    grid = load(args.grid)
    if fingerprint(grid) != config["grid_canonical_sha256"]:
        raise SystemExit("Incorrect aggregate grid.")
    rows = {}
    with tempfile.TemporaryDirectory() as scratch:
        x, frequencies = musical_fixture()
        for method in (config["preset"], "uniform_r3", "uniform_r2"):
            y = render(x, method, scratch, grid)
            labels = decode_motifs(y, frequencies)
            cents = []
            for hz in (83.3, 154.7, 286.9):
                input_tone = 0.28 * np.sin(np.arange(RATE) * 2 * np.pi * hz / RATE + 0.12)
                rendered = render(input_tone, method, scratch, grid)
                measured = crossing_hz(rendered[RATE // 5 : -RATE // 5])
                cents.append(round(float(abs(1200 * np.log2(measured / hz))), 4))
            rows[method] = {
                "decoded_motif_indices": labels,
                "exact_five_in_order": labels == list(range(5)),
                "duration_error_samples": abs(len(y) - samples_out(len(x))),
                "stationary_tone_absolute_cents": cents,
            }
    result = {
        "original_motif_frequencies_hz": frequencies,
        "known_tone_frequencies_hz": [83.3, 154.7, 286.9],
        "methods": rows,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
    print(json.dumps(rows[config["preset"]]))
