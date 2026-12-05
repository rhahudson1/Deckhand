import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

import numpy as np
from scipy.io import wavfile

from deckhand.music import (
    MODEL, RATE, MusicAnalyzer, _log_mel, _power_frames, _section_cues, _sections, drop_training_features,
)
from scripts.train_drop_model import house_example


def example_audio(seconds=12):
    t = np.arange(RATE * seconds) / RATE
    chord = sum(0.06 * np.sin(2 * np.pi * f * t) for f in (261.63, 329.63, 392))
    pulse = np.exp(-27 * np.mod(t, 0.5)) * np.sin(2 * np.pi * 56 * t) * 0.55
    return (pulse + chord).astype("f4")


class MusicTests(unittest.TestCase):
    def test_mel_frontend_matches_essentia(self):
        t = np.arange(6400) / RATE
        s = (0.04 * np.cos(2 * np.pi * 440 * t) + 0.12 * np.sin(2 * np.pi * (117*t + 1200*t*t))
             + 0.011 * np.random.default_rng(4).normal(size=len(t))).astype("f4")
        computed = _log_mel(_power_frames(s))[np.ix_([0, 4, 14, 24], [3, 11, 15, 24, 57, 84])]
        expected = [
            [4.250386, 2.467719, 2.750568, 0.895213, 0.417005, 0.605479],
            [0.693139, 1.842902, 2.377964, 0.314700, 1.083456, 0.927422],
            [0.942030, 1.632792, 2.325268, 1.455234, 0.719901, 1.193076],
            [0.501265, 1.014531, 2.320742, 1.338295, 1.011868, 1.043111],
        ]
        np.testing.assert_allclose(computed, expected, atol=1e-4)

    def test_real_dsp_with_missing_models_and_silence(self):
        with tempfile.TemporaryDirectory() as directory:
            analyzer = MusicAnalyzer(Path(directory))
            self.assertIsNone(analyzer.analyze(np.zeros(RATE * 3))["bpm"])
            result = analyzer.analyze(example_audio())
            self.assertAlmostEqual(result["bpm"], 120, delta=1)
            self.assertEqual(result["key"], "C major")
            self.assertEqual(result["embedding"], [])
            self.assertIsNone(result["model"])
            self.assertGreater(result["energy"], 0)
            quieter = analyzer.analyze(example_audio() * 0.05)
            self.assertAlmostEqual(result["energy"], quieter["energy"], delta=0.01)

    def test_drop_requires_embedding_boundary_and_returning_bass_and_attacks(self):
        vectors = np.eye(2, dtype="f4")
        sound = [(t, vectors[int(t >= 12)]) for t in range(26)]
        rising = [(t, -30 if t < 12 else -12, 0.15 if t < 12 else 2.5) for t in range(26)]
        steady = [(t, -12, 1) for t in range(26)]
        self.assertEqual(_section_cues(sound, steady)[0]["kind"], "section")
        cue = _section_cues(sound, rising)[0]
        self.assertEqual(cue["kind"], "drop")
        self.assertEqual(cue["source"], "model+dsp")
        self.assertAlmostEqual(cue["time"], 12, delta=1)
        self.assertEqual(_section_cues([(t, vectors[0]) for t in range(26)], rising), [])

    def test_trained_drop_head_on_unseen_waveforms(self):
        with tempfile.TemporaryDirectory() as directory:
            classifier = MusicAnalyzer(Path(directory)).drop_classifier
        self.assertEqual(classifier.training, "Synthetic house baseline")
        rng = np.random.default_rng(679)
        matches = []
        for kind in ("drop", "impact", "bassline", "breakdown"):
            output = []
            for _ in range(4):
                excerpt, timestamp = house_example(rng, kind)
                features = drop_training_features(excerpt, timestamp)
                output.append(classifier.predict(features) >= classifier.threshold)
            matches.append(sum(output))
        self.assertGreaterEqual(matches[0], 3)
        self.assertEqual(matches[1:], [0, 0, 0])

    def test_section_boundaries_cover_the_file(self):
        sections = _sections([
            {"kind": "section", "time": 16, "source": "model"},
            {"kind": "drop", "time": 24, "source": "drop-model+dsp"},
            {"kind": "vocal", "time": 30, "source": "model"},
        ], 45)
        self.assertEqual([(s["start"], s["end"]) for s in sections], [(0, 16), (16, 24), (24, 45)])
        self.assertEqual(sections[-1]["label"], "Possible drop")

    @unittest.skipUnless(shutil.which("ffmpeg"), "requires FFmpeg CLI")
    def test_file_import_surfaces_a_drop_from_the_trained_model(self):
        audio, expected = house_example(np.random.default_rng(679), "drop")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "generated house.wav"
            wavfile.write(path, RATE, audio)
            result = MusicAnalyzer(path.parent).analyze_file(path)
        drop = next(cue for cue in result["cues"] if cue["kind"] == "drop")
        self.assertAlmostEqual(drop["time"], expected, delta=1)
        self.assertEqual(drop["source"], "drop-model+dsp")
        self.assertGreaterEqual(drop["model_score"], .72)
        self.assertEqual(result["sections"][-1]["start"], drop["time"])

    def test_accelerator_failure_retries_and_retains_cpu_session(self):
        with tempfile.TemporaryDirectory() as directory:
            analyzer = MusicAnalyzer(Path(directory))
        bad = Mock()
        bad.run.side_effect = RuntimeError("provider error")
        bad.get_providers.return_value = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        cpu = Mock()
        cpu.run.return_value = ["output"]
        analyzer.base = bad
        analyzer._load_session = Mock(return_value=cpu)
        with self.assertLogs("deckhand.music", level="WARNING"):
            self.assertEqual(analyzer._run("base", [], {}), ["output"])
        self.assertIs(analyzer.base, cpu)
        self.assertEqual(analyzer.provider, "CPUExecutionProvider")

    @unittest.skipUnless(shutil.which("ffmpeg"), "requires FFmpeg CLI")
    def test_file_analysis_covers_both_sides_of_chunk_boundary(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "level change.wav"
            samples = example_audio(32)
            samples[:RATE * 16] *= 0.05
            wavfile.write(path, RATE, (samples * 32767).astype("<i2"))
            result = MusicAnalyzer(path.parent).analyze_file(path)
            self.assertAlmostEqual(result["duration"], 32)
            cue = next(c for c in result["cues"] if c["label"] == "Energy lift")
            self.assertAlmostEqual(cue["time"], 16, delta=1)
            self.assertEqual(cue["source"], "dsp")

    @unittest.skipUnless(os.environ.get("DECKHAND_TEST_MODELS"), "run with downloaded model assets")
    def test_offline_inference_with_published_weights(self):
        analyzer = MusicAnalyzer(Path(os.environ["DECKHAND_TEST_MODELS"]))
        result = analyzer.analyze(example_audio())
        self.assertEqual(result["model"], MODEL)
        self.assertEqual(len(result["embedding"]), 1280)
        self.assertAlmostEqual(np.linalg.norm(result["embedding"]), 1.0, places=4)
        self.assertTrue(0 <= result["vocal"] <= 1)
        self.assertTrue(0 <= result["happy_probability"] <= 1)
        self.assertEqual(len(result["mood_scores"]), 26)
        self.assertTrue({"Happy", "Party", "Relaxed", "Sad", "Aggressive", "Groovy", "Uplifting"}
                        <= result["mood_scores"].keys())
        self.assertTrue(all(0 <= p <= 1 for p in result["mood_scores"].values()))
        self.assertEqual(result["mood"], result["moods"][0] if result["moods"] else None)
        self.assertIsNotNone(analyzer.skey)

    @unittest.skipUnless(os.environ.get("DECKHAND_TEST_MODELS") and os.environ.get("DECKHAND_TEST_KEY_TRACK"),
                         "optional Deezer S-KEY upstream Nocturne fixture")
    def test_learned_key_on_reference_nocturne(self):
        analyzer = MusicAnalyzer(Path(os.environ["DECKHAND_TEST_MODELS"]))
        result = analyzer.analyze_file(Path(os.environ["DECKHAND_TEST_KEY_TRACK"]))
        self.assertEqual((result["key"], result["key_source"]), ("Eb major", "S-KEY"))
