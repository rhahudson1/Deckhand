"""Energy direction and ranking across measured and unmeasured tracks."""

import unittest

from deckhand.library import energy_direction, rank_track


class EnergyRankingTests(unittest.TestCase):
    def test_directional_priority_overrides_similarity_and_unknown_energy(self):
        source = {'energy': .50, 'bpm': 125., 'embedding': [1., 0.]}
        tracks = {
            'lower': {'energy': .32, 'bpm': 118., 'embedding': [0., 1.]},
            'hold': {'energy': .49, 'bpm': 122., 'embedding': [.5, .5]},
            'raise': {'energy': .68, 'bpm': 125., 'embedding': [1., 0.]},
            'unknown': {'bpm': 125., 'embedding': [1., 0.]},
        }
        for direction in ('lower', 'hold', 'raise'):
            with self.subTest(direction=direction):
                ranked = sorted(
                    tracks,
                    key=lambda name: (energy_direction(source, tracks[name], direction)[0],
                                      rank_track(source, tracks[name], direction)[0]),
                    reverse=True,
                )
                self.assertEqual(ranked[0], direction)
        self.assertGreater(rank_track(source, tracks['raise'], 'lower')[0],
                           rank_track(source, tracks['lower'], 'lower')[0])

    def test_invalid_measurements_have_no_direction(self):
        for energy in (None, float('nan'), float('inf'), -1., 1.01, '0.4', True):
            with self.subTest(energy=energy):
                self.assertEqual(
                    energy_direction({'energy': .5}, {'energy': energy}, 'raise'),
                    (0, 'Energy unavailable'),
                )

    def test_threshold_is_consistent_on_both_sides(self):
        source = {'energy': .5}
        self.assertEqual(energy_direction(source, {'energy': .58}, 'raise'), (2, 'Higher energy'))
        self.assertEqual(energy_direction(source, {'energy': .42}, 'lower'), (2, 'Lower energy'))
        self.assertEqual(energy_direction(source, {'energy': .421}, 'hold'), (2, 'Similar energy'))
