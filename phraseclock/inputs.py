# SPDX-License-Identifier: MPL-2.0
"""Read WAV members only and partition organizer pairs without exporting any identifier."""

import hashlib
from pathlib import PurePosixPath
import zipfile

from .waves import read, resample, sha, RATE

TRIMMED_DEV_SHA256 = "c1eaae54b7afd95ddaf6ee14a4af19d2364126dc0fa9e09d9edaead3e03b3f9a"


def entries(bundle, kind):
    result = {}
    for item in bundle.infolist():
        name = PurePosixPath(item.filename.replace("\\", "/"))
        if item.is_dir() or name.suffix.lower() != ".wav":
            continue
        if kind not in name.parts[:-1] and not (kind == "natural" and len(name.parts) == 1):
            continue
        if (
            name.is_absolute()
            or ".." in name.parts
            or any(part.startswith(".") or part == "__MACOSX" for part in name.parts)
        ):
            continue
        if name.name in result:
            raise ValueError("Duplicate source name.")
        result[name.name] = item
    return result


def partitions(names):
    # Exclude all groups used earlier from the fresh evaluation. The salt is provenance of exposure only.
    def key(name):
        digest = hashlib.sha256(("slowflow-v1-science|" + name).encode()).digest()
        return digest[0] & 1, int.from_bytes(digest[1:9], "big")

    old_development = sorted(
        (name for name in names if key(name)[0] == 0), key=lambda name: key(name)[1]
    )
    fresh = set(old_development[32:])
    calibration = [n for n in sorted(names) if n not in fresh]

    def internal(name):
        return (
            int.from_bytes(
                hashlib.sha256(("phrase-clock-official-v1|" + name).encode()).digest()[:8], "big"
            )
            % 3
        )

    return {
        "calibration": calibration,
        "holdout": [n for n in sorted(names) if n in fresh],
        "fit": [n for n in calibration if internal(n) != 0],
        "selection": [n for n in calibration if internal(n) == 0],
    }


def paired(path, split, limit=None):
    if sha(path) != TRIMMED_DEV_SHA256:
        raise ValueError("Expected the verified, organizer-trimmed official development archive.")
    with zipfile.ZipFile(path) as archive:
        source, slow = entries(archive, "natural"), entries(archive, "slow")
        if len(source) != 473 or set(source) != set(slow):
            raise ValueError("Expected the 473 organizer development pairs.")
        for name in partitions(source)[split][:limit]:
            x, xr = read(archive.read(source[name]))
            y, yr = read(archive.read(slow[name]))
            yield resample(x, xr, RATE), resample(y, yr, RATE)
