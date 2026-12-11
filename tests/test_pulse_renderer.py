# SPDX-License-Identifier: MPL-2.0
import unittest

import numpy as np

from phraseclock import pulses
from phraseclock.waves import RATE, samples_out


class PulseRendererTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            pulses.parselmouth_api()
        except ModuleNotFoundError:
            raise unittest.SkipTest("Optional pitch-synchronous renderer is not installed.")
        cls.grid = {"groups": {}, "population": np.arange(1, 10) / 10}

    def test_mixed_periodic_and_unvoiced_is_repeatable(self):
        rng = np.random.default_rng(35)
        x = np.r_[0.07 * rng.normal(size=11000),
                  0.16 * np.sin(2*np.pi*185*np.arange(30000)/RATE),
                  0.07 * rng.normal(size=5000)]
        first = pulses.resynthesize(x, "pulse_clock", self.grid)
        second = pulses.resynthesize(x, "pulse_clock", self.grid)
        self.assertEqual(len(first), samples_out(len(x)))
        self.assertTrue(np.array_equal(first, second))
        np.testing.assert_array_equal(x[:280], first[:280])
        np.testing.assert_array_equal(x[-280:], first[-280:])
        self.assertLess(float(np.abs(first).max()), 1)

    def test_silence_and_short_inputs_are_finite(self):
        for n in (3, 2300, 4500):
            x = np.zeros(n)
            y = pulses.resynthesize(x, "pulse_clock", self.grid)
            self.assertEqual(len(y), samples_out(n))
            self.assertTrue(np.all(y == 0))
