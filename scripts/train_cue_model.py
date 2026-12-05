"""Fit Deckhand's drop/vocal heads and measure them on held-out recordings."""

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import tempfile
from time import perf_counter

import numpy as np

from deckhand.cue_model import CUE_LABELS, EVENT_TOLERANCE, event_targets, fit_cue_model
from deckhand.music import MusicAnalyzer


@dataclass(frozen=True)
class Recording:
    audio: Path
    group: str
    labels: dict[str, list[float]]


def read_manifest(path):
    entries = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(entries, list) or not entries:
        raise ValueError("Expected a nonempty JSON list of recordings")
    recordings = []
    seen = set()
    for line, entry in enumerate(entries, start=1):
        if not isinstance(entry, dict):
            raise ValueError(f"Manifest entry {line} must be an object")
        audio, group = entry.get("audio"), entry.get("recording")
        if not isinstance(audio, str) or not audio.strip() or not isinstance(group, str) or not group.strip():
            raise ValueError(f"Manifest entry {line} needs audio and an original-recording group")
        path_to_audio = (path.parent / audio).resolve(strict=True)
        if not path_to_audio.is_file() or path_to_audio in seen:
            raise ValueError(f"Manifest entry {line} must reference a unique audio file")
        seen.add(path_to_audio)
        labels = {}
        for kind, key in (("drop", "drops"), ("vocal", "vocal_entries")):
            times = entry.get(key)
            if (not isinstance(times, list) or any(type(t) not in (int, float) or not math.isfinite(t) or t < 0
                                                  for t in times)):
                raise ValueError(f"Manifest entry {line}: {key} must list cue times in seconds, or [] if none")
            labels[kind] = sorted(set(map(float, times)))
        recordings.append(Recording(path_to_audio, group.strip().casefold(), labels))
    return recordings


def split_recordings(recordings, seed, test_fraction):
    groups = sorted({item.group for item in recordings})
    if len(groups) < 3:
        raise ValueError("Use at least three original-recording groups for a grouped holdout")
    if not 0 < test_fraction < 1:
        raise ValueError("Test fraction must be between zero and one")
    permutation = np.random.default_rng(seed).permutation(groups)
    test_count = min(len(groups) - 2, max(1, round(len(groups) * test_fraction)))
    holdout = set(permutation[:test_count])
    return ([item for item in recordings if item.group not in holdout],
            [item for item in recordings if item.group in holdout])


def score_cues(predictions, actual, tolerance=EVENT_TOLERANCE):
    """Match ordered cue times one-to-one within the tolerance."""
    guesses, truths = sorted(predictions), sorted(actual)
    offsets = []
    i = j = 0
    while i < len(guesses) and j < len(truths):
        delta = guesses[i] - truths[j]
        if abs(delta) <= tolerance:
            offsets.append(abs(delta))
            i += 1
            j += 1
        elif delta < 0:
            i += 1
        else:
            j += 1
    return len(offsets), len(guesses) - len(offsets), len(truths) - len(offsets), offsets


def summarize_scores(rows):
    matches = sum(row[0] for row in rows)
    false_alarms = sum(row[1] for row in rows)
    missed = sum(row[2] for row in rows)
    offsets = [offset for row in rows for offset in row[3]]
    report = {"matches": matches, "false_alarms": false_alarms, "missed": missed,
              "precision": round(matches / max(1, matches + false_alarms), 4),
              "recall": round(matches / max(1, matches + missed), 4),
              "f1": round(2 * matches / max(1, 2 * matches + false_alarms + missed), 4)}
    if offsets:
        report["median_absolute_error_seconds"] = round(float(np.median(offsets)), 4)
    return report


def _cue_features(analyzer, rec):
    duration, times, design, baseline = analyzer.cue_training_data(rec.audio)
    if any(t > duration for labels in rec.labels.values() for t in labels):
        raise ValueError(f"Cue outside the decoded recording: {rec.audio.name}")
    return times, design, baseline


def train_and_evaluate(analyzer, training, holdout, label_source):
    samples, targets = [], []
    for rec in training:
        times, design, _ = _cue_features(analyzer, rec)
        if not len(times):
            raise ValueError(f"No usable embedding and vocal context: {rec.audio.name}")
        targets.append(np.column_stack([event_targets(times, rec.labels[kind]) for kind in CUE_LABELS]))
        samples.append(design)
    model = fit_cue_model(np.concatenate(samples), np.concatenate(targets), label_source)
    by_kind = {kind: {"learned": [], "booth_baseline": []} for kind in CUE_LABELS}
    inference_ms = []
    for rec in holdout:
        times, design, baseline = _cue_features(analyzer, rec)
        start = perf_counter()
        learned = model.cues(times, design) if len(times) else []
        inference_ms.append((perf_counter() - start) * 1000)
        for kind, methods in by_kind.items():
            for name, cues in (("learned", learned), ("booth_baseline", baseline)):
                estimates = [cue["time"] for cue in cues if cue["kind"] == kind]
                methods[name].append(score_cues(estimates, rec.labels[kind]))
    return model, {
        "cue_metrics": {kind: {name: summarize_scores(rows) for name, rows in methods.items()}
                        for kind, methods in by_kind.items()},
        "tolerance_seconds": EVENT_TOLERANCE,
        "temporal_head_ms_per_recording": {"median": round(float(np.median(inference_ms)), 2),
                                           "p95": round(float(np.percentile(inference_ms, 95)), 2)},
    }


def write_json(path, document):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False, encoding="utf-8") as staged:
        temp = Path(staged.name)
        try:
            json.dump(document, staged, allow_nan=False)
        except BaseException:
            temp.unlink(missing_ok=True)
            raise
    try:
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path, help="JSON list of labeled audio files")
    parser.add_argument("--models", required=True, type=Path, help="Directory with the installed audio models")
    parser.add_argument("--output", required=True, type=Path, help="Destination cue-model.json")
    parser.add_argument("--metrics", type=Path, help="Optional holdout report as JSON")
    parser.add_argument("--label-source", default="Human-annotated tracks", help="Describe where the labels came from")
    parser.add_argument("--seed", type=int, default=442)
    parser.add_argument("--test-fraction", type=float, default=.25)
    args = parser.parse_args()
    try:
        if args.metrics and args.metrics.resolve() == args.output.resolve():
            raise ValueError("Use different paths for the model and metrics")
        if not args.label_source.strip():
            raise ValueError("Supply a label source")
        recordings = read_manifest(args.manifest)
        training, holdout = split_recordings(recordings, args.seed, args.test_fraction)
        analyzer = MusicAnalyzer(args.models)
        if analyzer.base is None or analyzer.voice is None:
            raise ValueError("Install the Discogs-EffNet and voice models before training")
        model, report = train_and_evaluate(analyzer, training, holdout, args.label_source.strip())
        report.update(label_source=model.label_source, seed=args.seed, embedding_provider=analyzer.provider,
                      training_tracks=len(training), training_recording_groups=len({r.group for r in training}),
                      held_out_tracks=len(holdout), held_out_recording_groups=len({r.group for r in holdout}))
        write_json(args.output, model.as_dict())
        if args.metrics:
            write_json(args.metrics, report)
    except (OSError, ValueError, RuntimeError) as error:
        parser.error(str(error))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
