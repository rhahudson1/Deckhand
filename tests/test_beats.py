import unittest

import numpy as np

from deckhand.beats import SAMPLE_RATE, beat_state, build_beat_grid


def pulse_track(bpm, seconds=24, start=.137, accented=True, jitter=0.):
    samples = np.zeros(round(seconds * SAMPLE_RATE), np.float32)
    t = np.arange(round(.08 * SAMPLE_RATE)) / SAMPLE_RATE
    kick = np.sin(2 * np.pi * (96 * t - 180 * t ** 2)) * np.exp(-38 * t)
    positions = np.arange(start, seconds - .11, 60 / bpm)
    positions += jitter * np.sin(.6 * np.arange(len(positions)))
    for i, at in enumerate(positions):
        frame = round(at * SAMPLE_RATE)
        volume = .8 if accented and i % 4 == 0 else .36
        samples[frame:frame + len(kick)] += volume * kick
    return samples, positions


class BeatGridTests(unittest.TestCase):
    def test_grid_tracks_observed_beats_and_bar_phase(self):
        samples, beats = pulse_track(126, jitter=.018)
        grid = build_beat_grid(samples)
        self.assertAlmostEqual(grid["bpm"], 126., delta=1.)
        self.assertGreater(grid["downbeat_confidence"], .65)
        for anchor in grid["times"]:
            self.assertLess(np.min(np.abs(beats - anchor)), .04)
        expected_start = beats[12]
        measured_start = grid["downbeats"][3]
        self.assertAlmostEqual(measured_start, expected_start, delta=.035)
        state = beat_state(grid, measured_start + .1, rate=1.06, source="file")
        self.assertEqual(state["beat_in_bar"], 1)
        self.assertAlmostEqual(state["phase"], .1 / (60. / 126), delta=.035)
        self.assertAlmostEqual(state["bpm"], 126 * 1.06, delta=3.)
        self.assertAlmostEqual(state["downbeat_in"], (beats[16] - expected_start - .1) / 1.06, delta=.045)

    def test_ambiguous_four_on_the_floor_does_not_invent_a_downbeat(self):
        samples, _ = pulse_track(124, start=.38, accented=False)
        grid = build_beat_grid(samples)
        self.assertAlmostEqual(grid["bpm"], 124., delta=.6)
        self.assertEqual(grid["downbeats"], [])
        state = beat_state(grid, 7.34)
        self.assertIsNone(state["beat_in_bar"])
        self.assertIsNone(state["downbeat_in"])

    def test_harmony_finds_bar_start_over_even_kicks(self):
        samples, beats = pulse_track(120, seconds=33, accented=False)
        for bar, at in enumerate(beats[::4]):
            start = round(at * SAMPLE_RATE)
            end = min(len(samples), start + 2 * SAMPLE_RATE)
            t = np.arange(end - start) / SAMPLE_RATE
            hz = (170, 225, 275, 340)[bar % 4]
            ramp = np.minimum(1., np.minimum(t, t[-1] - t) * 64)
            samples[start:end] += .045 * np.sin(2 * np.pi * hz * t) * ramp
        grid = build_beat_grid(samples)
        np.testing.assert_allclose(grid["downbeats"], beats[::4], atol=.04)

    def test_loud_offbeat_hats_do_not_move_the_kick_based_clock(self):
        samples, beats = pulse_track(128, start=.38, accented=False)
        rng = np.random.default_rng(919)
        t = np.arange(round(.035 * SAMPLE_RATE)) / SAMPLE_RATE
        noise = rng.normal(size=len(t)) * .68 * np.exp(-t * 90)
        hat = noise - np.roll(noise, 1)
        for at in beats + .5 * 60 / 128:
            start = round(at * SAMPLE_RATE)
            if start + len(hat) <= len(samples):
                samples[start:start + len(hat)] += hat
        grid = build_beat_grid(samples)
        np.testing.assert_allclose(grid["times"], beats, atol=.035)

    def test_separate_windows_follow_a_tempo_change_without_inventing_extra_beats(self):
        audio_a, _ = pulse_track(118, seconds=20)
        audio_b, _ = pulse_track(132, seconds=20, start=.23)
        grid = build_beat_grid(np.concatenate((audio_a, audio_b)))
        self.assertAlmostEqual(beat_state(grid, 5.)["bpm"], 118., delta=2.)
        self.assertAlmostEqual(beat_state(grid, 33.)["bpm"], 132., delta=2.)
        gaps = np.diff(grid["times"])
        self.assertGreater(float(min(gaps)), .29)

    def test_no_stale_beat_through_a_quiet_break_or_after_live_expiry(self):
        samples, _ = pulse_track(120, seconds=16)
        gap = np.zeros(10 * SAMPLE_RATE, np.float32)
        with_gap = build_beat_grid(np.concatenate((samples, gap, samples)))
        self.assertIsNone(beat_state(with_gap, 20.))
        live = build_beat_grid(samples)
        self.assertIsNone(beat_state(live, 18.5))
        self.assertIsNotNone(beat_state(live, 20.9, source="live"))
        self.assertIsNone(beat_state(live, 21.1, source="live"))
        self.assertIsNone(beat_state(build_beat_grid(np.concatenate((samples, gap))), 26.2, source="live"))

    def test_quiet_or_unstructured_input(self):
        self.assertIsNone(build_beat_grid(np.zeros(12 * SAMPLE_RATE)))
        rng = np.random.default_rng(410)
        self.assertIsNone(build_beat_grid(rng.normal(0., .02, 16 * SAMPLE_RATE)))
        samples, _ = pulse_track(122, seconds=16, jitter=.008)
        quiet = samples * (10 ** (-63 / 20) / np.std(samples))
        quiet += rng.normal(0., .00015, len(samples))
        self.assertAlmostEqual(build_beat_grid(quiet)["bpm"], 122., delta=.9)


if __name__ == "__main__":
    unittest.main()
