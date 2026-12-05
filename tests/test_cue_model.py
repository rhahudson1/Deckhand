import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from deckhand.cue_model import (
    EMBEDDING_SIZE, FEATURE_COUNT, CueModel, cue_feature_timeline, event_targets, fit_cue_model,
)
from deckhand.music import MusicAnalyzer, _with_learned_cues
from scripts.train_cue_model import Recording, score_cues, split_recordings, summarize_scores


class TemporalCueTests(unittest.TestCase):
    def test_features_respond_to_temporal_changes(self):
        vectors = np.eye(2, EMBEDDING_SIZE, dtype=np.float32)
        sound = [(t, vectors[int(t >= 12)]) for t in range(24)]
        voices = [(t, .08 if t < 12 else .88) for t in range(24)]
        rhythm = [(t, -20 if t < 12 else -9, 2., 1.) for t in range(24)]
        times, design = cue_feature_timeline(sound, voices, rhythm, 24.)
        self.assertEqual(design.shape, (len(times), FEATURE_COUNT))
        self.assertEqual(design.dtype, np.float32)
        steady = design[np.where(times == 7.)[0][0]]
        boundary = design[np.where(times == 12.)[0][0]]
        np.testing.assert_array_equal(steady[:2 * EMBEDDING_SIZE], 0.)
        np.testing.assert_array_equal(boundary[:2], [-1., 1.])
        self.assertEqual(len(cue_feature_timeline(sound, [], rhythm, 24.)[0]), 0)

    def test_fitted_heads_round_trip_and_keep_unscored_edges(self):
        times = np.arange(4., 34., .5)
        events = {"drop": [10., 28.], "vocal": [17., 22.]}
        labels = np.column_stack([event_targets(times, values) for values in events.values()])
        features = np.zeros((len(times), FEATURE_COUNT), dtype=np.float32)
        features[:, :2] = labels > 0
        model = fit_cue_model(features, labels, "Known synthetic features")
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "cue-model.json"
            path.write_text(json.dumps(model.as_dict()), encoding="utf-8")
            loaded = CueModel.load(path)
            self.assertEqual(MusicAnalyzer(path.parent).cue_model_version, loaded.version)
            self.assertEqual(len(loaded.version), 12)
            np.testing.assert_allclose(model.predict(features), loaded.predict(features), atol=1e-6)

        old_cues = [
            {"time": 1., "kind": "vocal", "label": "Edge", "source": "model"},
            {"time": 12., "kind": "drop", "label": "Fallback", "source": "drop-model+dsp"},
        ]
        cues = _with_learned_cues(old_cues, loaded, times, features)
        self.assertTrue(any(cue["time"] == 1. for cue in cues))
        self.assertFalse(any(cue["time"] == 12. for cue in cues))
        for kind, actual in events.items():
            guesses = [cue["time"] for cue in cues if cue["kind"] == kind and cue["source"] == "cue-model"]
            self.assertEqual(score_cues(guesses, actual)[:3], (2, 0, 0))

    def test_grouped_holdout_keeps_alternate_edits_together(self):
        groups = ["a", "b", "c", "a", "d", "b"]
        rows = [Recording(Path(f"edit{i}.wav"), group, {}) for i, group in enumerate(groups)]
        training, holdout = split_recordings(rows, 27, .5)
        self.assertEqual(len(training) + len(holdout), len(rows))
        self.assertTrue(set(r.group for r in training).isdisjoint(r.group for r in holdout))
        self.assertEqual((training, holdout), split_recordings(rows, 27, .5))

    def test_duplicate_guesses_do_not_inflate_hits(self):
        guesses = [10.0, 10.2, 48.]
        labels = [10., 33.]
        tally = score_cues(guesses, labels)
        self.assertEqual(tally, (1, 2, 1, [0.]))
        self.assertEqual(summarize_scores([tally])["recall"], .5)
