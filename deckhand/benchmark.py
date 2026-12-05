"""Measure the local stages of the booth against the same recording on two devices."""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from .alignment import RATE, describe, match_excerpt, read_audio
from .beats import build_beat_grid
from .music import MusicAnalyzer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('audio', type=Path, help='An audio file at least 16 seconds long')
    parser.add_argument('--models', type=Path, required=True)
    parser.add_argument('--windows', type=int, default=8)
    args = parser.parse_args()
    if not 1 <= args.windows <= 100:
        parser.error('--windows must be between 1 and 100')

    audio = read_audio(args.audio)
    if len(audio) < 16 * RATE:
        parser.error('Choose a recording of at least 16 seconds')
    analyzer = MusicAnalyzer(args.models)
    reference = [(args.audio.name, describe(audio))]
    analyzer.analyze(audio[:12 * RATE])
    times = {'analysis': [], 'beat_grid': [], 'one_reference_match': [], 'combined': []}
    detected = 0
    for offset in np.linspace(0, len(audio) - 16 * RATE, args.windows).astype(int):
        window = audio[offset:offset + 16 * RATE]
        start = time.perf_counter()
        analyzer.analyze(window[-12 * RATE:])
        analyzed = time.perf_counter()
        build_beat_grid(window)
        beat_done = time.perf_counter()
        match = match_excerpt(window[-10 * RATE:], reference)
        end = time.perf_counter()
        detected += match is not None
        times['analysis'].append(analyzed - start)
        times['beat_grid'].append(beat_done - analyzed)
        times['one_reference_match'].append(end - beat_done)
        times['combined'].append(end - start)
    print(json.dumps({
        'provider': analyzer.model_status,
        'windows': args.windows,
        'matches': detected,
        'milliseconds': {
            stage: {'median': round(float(np.median(values)) * 1_000, 1),
                    'p95': round(float(np.percentile(values, 95)) * 1_000, 1)}
            for stage, values in times.items()
        }
    }, indent=2))


if __name__ == '__main__':
    main()
