# SPDX-License-Identifier: MPL-2.0
import argparse
import json
from pathlib import Path
import sys

from .package import build, check
from . import clockgrid
from .render import ROOT
from .waves import OFFICIAL_TEST_SHA256, sha


def main():
    parser = argparse.ArgumentParser(
        description="Process or verify the pinned official speech competition data locally."
    )
    parser.add_argument("operation", choices=("build", "verify"))
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--renderer", choices=("original", "pulse-clock"), default="original",
        help="Select the original R3 release or the separately evaluated pitch-synchronous renderer.",
    )
    parser.add_argument(
        "--grid", type=Path, help="Verified aggregate grid produced by tools/fit_clock.py."
    )
    args = parser.parse_args()
    try:
        if args.operation == "build":
            cfg = json.loads((ROOT / "release.json").read_text(encoding="utf8"))
            grid = None
            if cfg["preset"] in clockgrid.PRESETS:
                grid = clockgrid.load(args.grid) if args.grid else None
                if grid is None or clockgrid.fingerprint(grid) != cfg["grid_canonical_sha256"]:
                    raise ValueError("Provide the frozen aggregate official grid.")
            preset = cfg["preset"] if args.renderer == "original" else "pulse_clock"
            result = build(args.input, args.output, preset, args.workers, grid=grid)
        else:
            if sha(args.input) != OFFICIAL_TEST_SHA256:
                raise ValueError("Incorrect official test archive.")
            result = check(args.input, args.output)
            result.update(archive_sha256=sha(args.output), archive_bytes=args.output.stat().st_size)
        args.report.parent.mkdir(parents=True, exist_ok=True)
        content = json.dumps(result, indent=2)
        args.report.write_text(content + "\n", encoding="utf8")
        print(content)
    except Exception as e:
        print(
            f"Private file operation stopped ({type(e).__name__}). No clip identifiers were logged.",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
