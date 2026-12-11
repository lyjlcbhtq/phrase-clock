# SPDX-License-Identifier: MPL-2.0
import hashlib
import io
import math
import wave
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

RATE = 48000
OFFICIAL_TEST_SHA256 = "a23918e0f1f24c7ace584b446d049744ab10802a109c0a9d1a3081e29a13036b"


def sha(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def read(raw):
    with wave.open(io.BytesIO(raw)) as handle:
        if (handle.getnchannels(), handle.getsampwidth(), handle.getcomptype()) != (1, 2, "NONE"):
            raise ValueError("Expected a mono PCM16 WAV.")
        length, rate = handle.getnframes(), handle.getframerate()
        pcm = handle.readframes(length)
    if len(pcm) != 2 * length or not length:
        raise ValueError("Truncated or empty WAV.")
    return np.frombuffer(pcm, dtype="<i2").astype(np.float64) / 32768, rate


def write(x, rate=RATE):
    if np.ndim(x) != 1 or len(x) == 0 or not np.all(np.isfinite(x)):
        raise ValueError("Expected finite mono PCM.")
    result = io.BytesIO()
    with wave.open(result, "wb") as handle:
        handle.setparams((1, 2, rate, 0, "NONE", "not compressed"))
        handle.writeframes(np.clip(np.rint(x * 32768), -32768, 32767).astype("<i2").tobytes())
    return result.getvalue()


def resample(x, old, new):
    if old == new:
        return x
    divisor = math.gcd(old, new)
    return resample_poly(x, new // divisor, old // divisor, padtype="line")


def samples_out(length):
    return (17 * length + 5) // 10
