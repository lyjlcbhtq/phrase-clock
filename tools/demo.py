# SPDX-License-Identifier: MPL-2.0
"""Render a five-note timing demonstration without downloading a speech corpus."""

import argparse
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]
from phraseclock.pulses import resynthesize
from phraseclock.waves import RATE, samples_out, write
from test_phraseclock import decode_motifs, musical_fixture


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "examples")
    args = parser.parse_args()
    source, tones = musical_fixture()
    uniform_grid = {"groups": {}, "population": (np.arange(1, 10) / 10).tolist()}
    slow = resynthesize(source, "pulse_clock", uniform_grid)
    if len(slow) != samples_out(len(source)) or decode_motifs(slow, tones) != list(range(5)):
        raise RuntimeError("The five-note timing or order check failed.")
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "original.wav").write_bytes(write(source))
    (args.output / "slow.wav").write_bytes(write(slow))
    print(f"Five tones in order at 48 kHz. Original {len(source)/RATE:.3f}s, slowed {len(slow)/RATE:.3f}s.")


if __name__ == "__main__":
    main()
