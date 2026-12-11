# SPDX-License-Identifier: MPL-2.0
from pathlib import Path
import tempfile
import unittest
import zipfile

import numpy as np
from scipy import signal

from phraseclock import clockgrid
from phraseclock.inputs import entries, partitions
from phraseclock.package import build, check
from phraseclock.render import render, version
from phraseclock.rhythm import PRESETS, schedule
from phraseclock.validation import describe, measures
from phraseclock.waves import read, samples_out, sha, write, RATE


def musical_fixture():
    """Five original non-speech musical tones separated by quiet, with differing native durations."""
    data = [np.zeros(1100)]
    frequencies = [310, 590, 940, 1460, 2380]
    for frequency, duration in zip(frequencies, [0.12, 0.22, 0.10, 0.16, 0.20]):
        t = np.arange(round(RATE * duration)) / RATE
        envelope = signal.windows.tukey(len(t), alpha=0.18)
        data.extend([0.29 * np.sin(2 * np.pi * frequency * t) * envelope, np.zeros(3100)])
    return np.concatenate(data), frequencies


def decode_motifs(x, frequencies):
    width = 1440
    hop = 360
    blocks = np.lib.stride_tricks.sliding_window_view(x, width)[::hop]
    power = abs(np.fft.rfft(blocks * np.hanning(width), 4096, axis=1)) ** 2
    bins = np.rint(np.array(frequencies) * 4096 / RATE).astype(int)
    levels = np.stack([np.max(power[:, i - 3 : i + 4], axis=1) for i in bins], axis=1)
    labels = np.argmax(levels, axis=1)
    labels[np.max(levels, axis=1) < np.max(levels) * 0.045] = -1
    parts = []
    start = 0
    for j in range(1, len(labels) + 1):
        if j == len(labels) or labels[j] != labels[start]:
            if labels[start] >= 0 and j - start >= 5:
                parts.append(int(labels[start]))
            start = j
    return parts


def crossing_hz(x):
    k = np.flatnonzero((x[:-1] <= 0) & (x[1:] > 0))
    times = k - x[k] / (x[k + 1] - x[k])
    return RATE * (len(times) - 1) / (times[-1] - times[0])


class PhraseTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def test_software_release(self):
        self.assertEqual(version(), "4.0.0")

    def test_all_keyframes_are_increasing_and_end_at_the_exact_length(self):
        x, _ = musical_fixture()
        for name in PRESETS:
            src, dest = schedule(x, name)
            self.assertTrue((np.diff(src) > 0).all() and (np.diff(dest) > 0).all())
            self.assertEqual(
                (src[0], src[-1], dest[0], dest[-1]), (0, len(x), 0, (17 * len(x) + 5) // 10)
            )
        src, dest = schedule(x, "even")
        self.assertGreater(np.max(np.abs(src * 1.7 - dest)), 200)

    def test_all_five_generated_motifs_survive_in_order_once(self):
        x, frequencies = musical_fixture()
        self.assertEqual(decode_motifs(x, frequencies), list(range(5)))
        for method in ("even", "tail", "uniform_r3"):
            with self.subTest(method=method):
                y = render(x, method, self.root)
                self.assertEqual(decode_motifs(y, frequencies), list(range(5)))

    def test_r2_comparator_retains_motif_frequency_order(self):
        x, frequencies = musical_fixture()
        labels = decode_motifs(render(x, "uniform_r2", self.root), frequencies)
        self.assertEqual(sorted(set(labels)), list(range(5)))
        self.assertTrue(all(a <= b for a, b in zip(labels, labels[1:])))

    def test_pitch_on_three_stationary_signals(self):
        for hz in (83.3, 154.7, 286.9):
            t = np.arange(RATE) / RATE
            x = 0.28 * np.sin(2 * np.pi * hz * t + 0.12)
            out = render(x, "even", self.root)
            measured = crossing_hz(out[RATE // 5 : -RATE // 5])
            self.assertLess(abs(1200 * np.log2(measured / hz)), 8)

    def test_unpadded_native_boundaries_and_zero_input(self):
        t = np.arange(39001) / RATE
        x = 0.25 * np.sin(2 * np.pi * 165 * t + 0.2)
        y = render(x, "even", self.root)
        self.assertEqual(len(y), samples_out(len(x)))
        np.testing.assert_array_equal(x[:280], y[:280])
        np.testing.assert_array_equal(x[-280:], y[-280:])
        self.assertLess(np.max(abs(render(np.zeros(21001), "even", self.root))), 1 / 32768)

    def test_validation_detects_identity_alignment_and_frequency(self):
        x, _ = musical_fixture()
        features = describe(x)
        expected = np.arange(len(features.level)) * 0.01 / features.seconds
        outcome = measures(features, features, expected)
        self.assertLess(outcome["median_pitch_difference_cents"], 0.01)
        self.assertLess(outcome["median_timing_error_ms"], 0.1)
        self.assertGreater(outcome["mean_filterbank_shape_cosine"], 0.999)

    def test_grid_is_anonymous_and_source_inputs_are_bounded(self):
        x, _ = musical_fixture()
        grid = {"population": np.round(clockgrid.KNOTS**1.04, 6).tolist(), "groups": {}}
        a, b = clockgrid.warp(x, "clock_half", grid)
        self.assertEqual((a[-1], b[-1]), (len(x), samples_out(len(x))))
        self.assertTrue((np.diff(b) > 0).all())
        y = render(x, "clock_half", self.root, grid)
        self.assertEqual(decode_motifs(y, [310, 590, 940, 1460, 2380]), list(range(5)))

    def test_folds_are_exclusive_and_contained_in_calibration(self):
        groups = partitions([f"fixture{i}.wav" for i in range(600)])
        self.assertEqual(set(groups["fit"]) | set(groups["selection"]), set(groups["calibration"]))
        self.assertFalse(set(groups["fit"]) & set(groups["selection"]))
        self.assertFalse(set(groups["calibration"]) & set(groups["holdout"]))

    def test_wav_decoding_refuses_truncation(self):
        with self.assertRaises(ValueError):
            read(write(np.ones(300) * 0.1)[:-10])

    def test_official_test_archive_has_flat_source_members(self):
        source = self.root / "flat.zip"
        x, _ = musical_fixture()
        with zipfile.ZipFile(source, "w") as z:
            z.writestr("fixture.wav", write(x))
            z.writestr("metadata.tsv", "unread")
        with zipfile.ZipFile(source) as z:
            self.assertEqual(set(entries(z, "natural")), {"fixture.wav"})
            self.assertEqual(set(entries(z, "slow")), set())
        result = build(source, self.root / "packed.zip", "even", workers=1, expected=1, official=False)
        self.assertEqual(result["verified_files"], 1)

    def test_zip_normal_entry_point_parallel_determinism_and_independent_parse(self):
        x, _ = musical_fixture()
        source = self.root / "items.zip"
        with zipfile.ZipFile(source, "w") as z:
            z.writestr("test/natural/tone-a.wav", write(x))
            z.writestr("test/natural/tone-b.wav", write(x[:-11]))
            z.writestr("metadata.tsv", "unread")
        first, second = self.root / "first.zip", self.root / "second.zip"
        a = build(source, first, "even", workers=1, expected=2, official=False)
        b = build(source, second, "even", workers=2, expected=2, official=False)
        self.assertEqual(a["archive_sha256"], b["archive_sha256"])
        self.assertEqual(check(source, first, expected=2)["max_duration_error_samples"], 0)
        with zipfile.ZipFile(first) as z:
            self.assertEqual(z.namelist(), ["tone-a.wav", "tone-b.wav"])
        before = sha(first)
        with self.assertRaises(ValueError):
            build(source, first, "even", expected=3, official=False)
        self.assertEqual(sha(first), before)
        with self.assertRaises(ValueError):
            build(source, first, "even")


if __name__ == "__main__":
    unittest.main()
