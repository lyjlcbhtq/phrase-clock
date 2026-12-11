# SPDX-License-Identifier: MPL-2.0
"""Summarize normalized timing percentiles on the organizer-only internal fit fold."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from phraseclock.clockgrid import group, KNOTS
from phraseclock.inputs import paired
from phraseclock.validation import describe, matched


def summarize(dev):
    rows = []
    labels = []
    for src, human in paired(dev, "fit"):
        a, b = describe(src), describe(human)
        observed = matched(a, b) * 0.01 / b.seconds
        points = np.interp(KNOTS, np.arange(len(observed)) * 0.01 / a.seconds, observed)
        rows.append(points)
        labels.append(group(src))
    rows = np.asarray(rows)
    labels = np.asarray(labels)
    population = np.median(rows, axis=0)
    grouped = {}
    counts = {}
    for key in sorted(set(labels)):
        select = rows[labels == key]
        counts[str(key)] = len(select)
        if len(select) >= 12:
            grouped[str(key)] = np.round(0.5 * population + 0.5 * np.median(select, axis=0), 6).tolist()
    return {
        "source": "official development fit fold only",
        "statistic": "normalized human time at source deciles",
        "fit_pairs": len(rows),
        "count_by_group": counts,
        "population": np.round(population, 6).tolist(),
        "groups": grouped,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dev", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    try:
        result = summarize(args.dev)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
        print(
            json.dumps(
                {
                    "official_fit_pairs": result["fit_pairs"],
                    "aggregate_grid_rows": 1 + len(result["groups"]),
                }
            )
        )
    except Exception as e:
        print(f"Official aggregate timing calculation stopped ({type(e).__name__}).", file=sys.stderr)
        raise SystemExit(1)
