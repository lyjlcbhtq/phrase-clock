# SPDX-License-Identifier: MPL-2.0
"""Build and independently reread the private, flat 48 kHz competition archive."""

from collections import deque
from concurrent.futures import ProcessPoolExecutor
import io
import os
from pathlib import Path
import tempfile
import time
import wave
import zipfile

import numpy as np

from .inputs import entries
from . import pulses
from .render import render, version
from .waves import OFFICIAL_TEST_SHA256, RATE, read, sha, write


def payload(raw, preset, scratch, grid=None):
    x, rate = read(raw)
    if rate != RATE:
        raise ValueError("The official test release must be native 48 kHz.")
    return write(render(x, preset, scratch, grid))


def independent_pcm(raw):
    with wave.open(io.BytesIO(raw)) as wav:
        if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth(), wav.getcomptype()) != (
            48000,
            1,
            2,
            "NONE",
        ):
            raise ValueError("A WAV has an incorrect format.")
        frames = wav.getnframes()
        data = wav.readframes(frames)
    if len(data) != 2 * frames:
        raise ValueError("Truncated PCM data.")
    samples = np.frombuffer(data, dtype="<i2")
    full = int(np.count_nonzero((samples == -32768) | (samples == 32767)))
    return frames, data[:560], data[-560:], full


def check(source, target, expected=1934):
    n_in = n_out = full_in = full_out = 0
    with zipfile.ZipFile(source) as original, zipfile.ZipFile(target) as submitted:
        natural = entries(original, "natural")
        names = submitted.namelist()
        if len(natural) != expected or len(names) != expected or set(names) != set(natural):
            raise ValueError("Input and output counts or filename sets differ.")
        for name in names:
            if "/" in name or "\\" in name:
                raise ValueError("Output filenames must be at the ZIP root.")
            n, a, b, full = independent_pcm(original.read(natural[name]))
            full_in += full
            m, c, d, full = independent_pcm(submitted.read(name))
            full_out += full
            if m != (17 * n + 5) // 10 or (a, b) != (c, d):
                raise ValueError("An output failed its exact length or endpoint PCM comparison.")
            n_in += n
            n_out += m
    return {
        "verified_files": expected,
        "input_frames": n_in,
        "output_frames": n_out,
        "max_duration_error_samples": 0,
        "bit_exact_pcm_frames_each_edge": 280,
        "input_full_scale_samples": full_in,
        "output_full_scale_samples": full_out,
        "channels": 1,
        "sample_rate": 48000,
        "pcm_bits": 16,
    }


def build(source, target, preset, workers=4, expected=1934, official=True, grid=None):
    source, target = Path(source), Path(target)
    if source.resolve() == target.resolve() or not 1 <= workers <= 12:
        raise ValueError("Invalid input/output paths or worker count.")
    source_hash = sha(source)
    if official and source_hash != OFFICIAL_TEST_SHA256:
        raise ValueError("The input is not the pinned official test download.")
    start = time.perf_counter()
    if preset in pulses.PRESETS:
        pm = pulses.parselmouth_api()
        renderer = f"Praat {pm.PRAAT_VERSION} via Parselmouth {pm.__version__}"
    else:
        renderer = f"Rubber Band {version()}"
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tempname = tempfile.mkstemp(dir=target.parent, suffix=".partial")
    os.close(fd)
    temp = Path(tempname)
    scratch = target.parent / "scratch"
    try:
        with (
            zipfile.ZipFile(source) as original,
            zipfile.ZipFile(temp, "w") as output,
            ProcessPoolExecutor(max_workers=workers) as pool,
        ):
            natural = entries(original, "natural")
            if len(natural) != expected:
                raise ValueError("Incorrect count for the official test set.")
            pending = deque()

            def flush_one():
                name, job = pending.popleft()
                info = zipfile.ZipInfo(name, date_time=(2026, 12, 11, 0, 0, 0))
                info.compress_type = zipfile.ZIP_DEFLATED
                output.writestr(info, job.result(), compresslevel=1)

            for name in sorted(natural):
                job = pool.submit(payload, original.read(natural[name]), preset, scratch, grid)
                pending.append((name, job))
                if len(pending) >= 2 * workers:
                    flush_one()
            while pending:
                flush_one()
        result = check(source, temp, expected)
        temp.replace(target)
    finally:
        temp.unlink(missing_ok=True)
    result.update(
        archive_bytes=target.stat().st_size,
        archive_sha256=sha(target),
        official_source_sha256=source_hash,
        renderer=renderer,
        preset=preset,
        build_seconds=round(time.perf_counter() - start, 3),
    )
    return result
