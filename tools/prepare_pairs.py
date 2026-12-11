# SPDX-License-Identifier: MPL-2.0
"""Reproduce the official-development-only acoustic trimming without models or transcript access."""

import argparse
import ast
import json
import os
from pathlib import Path, PurePosixPath
import sys
import tarfile
import tempfile
import zipfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from phraseclock.waves import read, sha, write

RAW_DEV = "1f7ab9ae1095469b288b9744a26e717fd856ddf6282177136a235d921cdd63dd"
HELPER = "f0b23af2873648e1a1d905ccbc647a2e59e7512ba8d11ec18fff8a519e9a288f"


def prepare(raw, helper, destination):
    import librosa

    if sha(raw) != RAW_DEV or sha(helper) != HELPER:
        raise ValueError("This preparation command accepts only the documented organizer files.")
    tree = ast.parse(Path(helper).read_text(encoding="utf-8-sig"))
    function = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "energy_span"]
    if len(function) != 1:
        raise ValueError("Organizer acoustic fallback interface changed.")
    namespace = {"np": np, "librosa": librosa, "SR": 16000}
    exec(
        compile(ast.Module(function, type_ignores=[]), "<official-acoustic-function>", "exec"),
        namespace,
    )
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, tmp = tempfile.mkstemp(dir=destination.parent, suffix=".partial")
    os.close(descriptor)
    interim = Path(tmp)
    sides = {"natural": set(), "slow": set()}
    try:
        with tarfile.open(raw, "r|gz") as archive, zipfile.ZipFile(interim, "w") as result:
            for member in archive:
                path = PurePosixPath(member.name)
                tags = set(path.parts[:-1]).intersection(sides)
                if not member.isfile() or path.suffix.lower() != ".wav" or len(tags) != 1:
                    continue
                tag = tags.pop()
                if path.name in sides[tag] or ".." in path.parts or path.is_absolute():
                    raise ValueError("Unexpected organizer member structure.")
                sides[tag].add(path.name)
                with archive.extractfile(member) as stream:
                    x, rate = read(stream.read())
                # The organizer analyzes mono float32 at 16 kHz. Keep each original rate in the output.
                at16 = librosa.resample(
                    y=x.astype(np.float32), orig_sr=rate, target_sr=16000, res_type="soxr_hq"
                )
                first, last = namespace["energy_span"](at16)
                start = max(0, round(first * rate / 16000))
                end = min(len(x), round(last * rate / 16000))
                if end <= start:
                    raise ValueError("Empty trimmed interval.")
                info = zipfile.ZipInfo(tag + "/" + path.name, date_time=(2026, 1, 1, 0, 0, 0))
                info.compress_type = zipfile.ZIP_DEFLATED
                result.writestr(info, write(x[start:end], rate), compresslevel=1)
        if sides["natural"] != sides["slow"] or len(sides["natural"]) != 473:
            raise ValueError("The archive does not contain the documented pairs.")
        interim.replace(destination)
    finally:
        interim.unlink(missing_ok=True)
    return {
        "pairs": 473,
        "alignment_models_loaded": 0,
        "speech_transcripts_read": 0,
        "trimmed_sha256": sha(destination),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--helper", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        print(json.dumps(prepare(args.archive, args.helper, args.output), indent=2))
    except Exception as e:
        print(f"Local official preparation stopped ({type(e).__name__}).", file=sys.stderr)
        raise SystemExit(1)
