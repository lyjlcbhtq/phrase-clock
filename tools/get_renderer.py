# SPDX-License-Identifier: MPL-2.0
"""Prepare only the pinned open-source Windows software release, without fetching any audio."""

import hashlib
import io
from pathlib import Path, PurePosixPath
from urllib.request import urlopen
import zipfile

ROOT = Path(__file__).resolve().parents[1]
URL = "https://breakfastquay.com/files/releases/rubberband-4.0.0-gpl-executable-windows.zip"
DIGEST = "f2d47fc64dbb42f6cc62edf7933ac4fa89d8f0ef8b9cf97b6afc263a7fe05644"


def prepare():
    dest = ROOT / ".work/renderer"
    dest.mkdir(parents=True, exist_ok=True)
    cache = dest / "rubberband-4.0.0-win.zip"
    if cache.is_file():
        raw = cache.read_bytes()
    else:
        with urlopen(URL, timeout=60) as stream:
            raw = stream.read()
    if hashlib.sha256(raw).hexdigest() != DIGEST:
        raise RuntimeError("Renderer download differs from the pinned public software release.")
    if not cache.is_file():
        cache.write_bytes(raw)
    wanted = {"rubberband.exe", "sndfile.dll", "COPYING.txt", "README.txt"}
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        for entry in z.infolist():
            basename = PurePosixPath(entry.filename).name
            if basename in wanted:
                (dest / basename).write_bytes(z.read(entry))
                wanted.remove(basename)
    if wanted:
        raise RuntimeError("One or more renderer components are missing.")
    print("Rubber Band 4.0.0 software verified and prepared.")


if __name__ == "__main__":
    prepare()
