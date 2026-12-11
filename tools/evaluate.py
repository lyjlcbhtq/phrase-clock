# SPDX-License-Identifier: MPL-2.0
import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from phraseclock.inputs import paired
from phraseclock.render import render, version
from phraseclock.rhythm import PRESETS
from phraseclock import clockgrid, pulses
from phraseclock.validation import describe, matched, measures


def compute(item, methods, scratch, grid=None):
    x, human = item
    source, reference = describe(x), describe(human)
    fractions = matched(source, reference) * 0.01 / reference.seconds
    result = {}
    for method in methods:
        y = render(x, method, scratch, grid)
        result[method] = measures(source, describe(y), fractions)
    return result


def collect(rows, methods):
    combined = {}
    for method in methods:
        stats = {}
        for key in rows[0][method]:
            values = [r[method][key] for r in rows if r[method][key] is not None]
            if values:
                stats[key] = {
                    "mean": round(float(np.mean(values)), 6),
                    "median": round(float(np.median(values)), 6),
                    "p90": round(float(np.percentile(values, 90)), 6),
                    "count": len(values),
                }
        combined[method] = stats
    differences = {}
    if "uniform_r3" in methods:
        for method in methods:
            if method == "uniform_r3":
                continue
            diffs = {}
            for key in rows[0][method]:
                arr = np.array(
                    [
                        r[method][key] - r["uniform_r3"][key]
                        for r in rows
                        if r[method][key] is not None and r["uniform_r3"][key] is not None
                    ]
                )
                if len(arr):
                    draws = np.random.default_rng(5112026).choice(
                        arr, size=(2000, len(arr)), replace=True
                    )
                    diffs[key] = {
                        "mean": round(float(np.mean(arr)), 6),
                        "bootstrap_95": np.round(
                            np.percentile(draws.mean(axis=1), [2.5, 97.5]), 6
                        ).tolist(),
                        "count": len(arr),
                    }
            differences[method] = diffs
    return {"pairs": len(rows), "methods": combined, "paired_difference_from_uniform_r3": differences}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dev", required=True, type=Path)
    p.add_argument("--split", choices=("calibration", "selection", "holdout"), required=True)
    p.add_argument(
        "--methods",
        nargs="+",
        choices=[*PRESETS, *clockgrid.PRESETS, *pulses.PRESETS, "uniform_r3", "uniform_r2"],
        required=True,
    )
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--limit", type=int)
    p.add_argument("--report", required=True, type=Path)
    p.add_argument("--grid", type=Path)
    a = p.parse_args()
    try:
        if not 1 <= a.workers <= 12 or a.limit is not None and a.limit <= 0:
            raise ValueError()
        renderers = []
        if any(method not in pulses.PRESETS for method in a.methods):
            renderers.append(f"Rubber Band {version()}")
        if any(method in pulses.PRESETS for method in a.methods):
            pm = pulses.parselmouth_api()
            renderers.append(f"Praat {pm.PRAAT_VERSION} via Parselmouth {pm.__version__}")
        begin = time.perf_counter()
        scratch = ROOT / "private/scratch"
        grid = clockgrid.load(a.grid) if a.grid else None
        rows = []
        with ProcessPoolExecutor(max_workers=a.workers) as pool:
            queue = deque()
            for item in paired(a.dev, a.split, a.limit):
                queue.append(pool.submit(compute, item, a.methods, scratch, grid))
                if len(queue) >= a.workers * 2:
                    rows.append(queue.popleft().result())
            while queue:
                rows.append(queue.popleft().result())
        if not rows:
            raise ValueError()
        result = collect(rows, a.methods)
        result.update(
            split=a.split, renderer="; ".join(renderers), seconds=round(time.perf_counter() - begin, 3)
        )
        a.report.parent.mkdir(parents=True, exist_ok=True)
        a.report.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
        print(
            json.dumps({"official_pairs_completed": len(rows), "split": a.split, "methods": a.methods})
        )
    except Exception as e:
        print(
            f"Official aggregate evaluation stopped ({type(e).__name__}); no recording details were logged.",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
