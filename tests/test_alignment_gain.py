import unittest

import numpy as np

from deckhand.alignment import RATE, describe, match_excerpt


class MicrophoneGainTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(6)
        time = np.arange(RATE // 4) / RATE
        envelope = np.sin(np.pi * np.arange(len(time)) / len(time)) ** 2
        frequencies = rng.choice(np.geomspace(110, 2800, 42), (120, 2))
        song = np.concatenate([
            envelope * (.48 * np.sin(2 * np.pi * first * time)
                        + .34 * np.sin(2 * np.pi * second * time))
            for first, second in frequencies
        ]).astype(np.float32)
        cls.references = [('song', describe(song))]
        clip = song[10 * RATE:20 * RATE]
        cls.unit_clip = clip / np.sqrt(np.mean(clip * clip))
        cls.noise = rng.normal(0, .00025, len(clip)).astype(np.float32)

    def test_quiet_music_with_noise_matches_at_the_original_offset(self):
        quiet = self.unit_clip * 10 ** (-68 / 20) + self.noise
        match = match_excerpt(quiet, self.references)
        self.assertIsNotNone(match)
        self.assertEqual(match.track_id, 'song')
        self.assertAlmostEqual(match.position, 20., delta=.2)

    def test_gain_does_not_identify_hiss_or_near_silence_with_dc_offset(self):
        for excerpt in (self.noise, .04 + self.unit_clip * 1.e-5):
            with self.subTest(rms=float(np.std(excerpt))):
                self.assertIsNone(match_excerpt(excerpt, self.references))
