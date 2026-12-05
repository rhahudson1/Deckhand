"""Generate labeled synthetic audio for exercising the cue training pipeline."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.io.wavfile import write

from deckhand.music import RATE


DROP_BEATS = (32, 96)
VOICE_BEATS = (54, 118)


def synthesize_edit(index):
    rng = np.random.default_rng(2901 + index)
    beat_seconds = 60 / rng.uniform(113, 137)
    seconds = np.arange(round(144 * beat_seconds * RATE)) / RATE
    beats = seconds / beat_seconds
    kick_phase = seconds % beat_seconds
    hat_phase = (seconds - 0.5 * beat_seconds) % beat_seconds
    root = rng.uniform(43, 59)
    bass = (np.sin(2 * np.pi * root * seconds) + 0.16 * np.sin(4 * np.pi * root * seconds))
    bass *= 0.7 + 0.3 * np.sin(2 * np.pi * beats) ** 2
    kick = np.sin(2 * np.pi * (49 * kick_phase + 1.7 * (1 - np.exp(-65 * kick_phase))))
    kick *= np.exp(-23 * kick_phase)
    hats = rng.normal(0, 1, len(seconds)) * np.exp(-60 * hat_phase)
    groove = np.full(len(seconds), 0.42)
    for beat in DROP_BEATS:
        build = (beats >= beat - 6) & (beats < beat)
        groove[build] = np.interp(beats[build], [beat - 6, beat - 2, beat], [0.31, 0.13, 0.03])
        groove[(beats >= beat) & (beats < beat + 12)] = rng.uniform(0.73, 0.88)
    for beat in (16, 76):
        groove += 0.28 * np.exp(-((beats - beat) / 0.43) ** 2)
    bed = 0.022 * (np.sin(2 * np.pi * 4 * root * seconds) + np.sin(2 * np.pi * 6 * root * seconds))
    audio = bed + groove * (0.66 * kick + 0.25 * bass + 0.075 * hats)
    for beat in VOICE_BEATS:
        region = (beats >= beat) & (beats < beat + 10)
        phrase_time = seconds[region] - beat * beat_seconds
        pitch = rng.uniform(145, 215) + 16 * np.sin(2 * np.pi * 0.8 * phrase_time)
        pitch += 3 * np.sin(2 * np.pi * 5.3 * phrase_time)
        phase = 2 * np.pi * np.cumsum(pitch) / RATE
        vowel = np.zeros(len(phase))
        for harmonic in range(1, 16):
            frequency = harmonic * pitch
            formants = np.exp(-((frequency - 540) / 260) ** 2) + 0.55 * np.exp(-((frequency - 1450) / 530) ** 2)
            vowel += formants * np.sin(harmonic * phase) / harmonic
        syllable = 0.45 + 0.55 * np.sin(2 * np.pi * 1.3 * phrase_time) ** 2
        audio[region] += 0.18 * syllable * vowel
    audio += 0.003 * rng.normal(0, 1, len(seconds))
    pcm = np.round(np.clip(audio, -1, 1) * 32767).astype(np.int16)
    return pcm, [round(beat * beat_seconds, 3) for beat in DROP_BEATS], [
        round(beat * beat_seconds, 3) for beat in VOICE_BEATS
    ]


def generate(output, count):
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    for index in range(count):
        name = f"synthetic-edit-{index + 1:02d}"
        pcm, drops, vocals = synthesize_edit(index)
        write(output / f"{name}.wav", RATE, pcm)
        rows.append({"audio": f"{name}.wav", "recording": name, "drops": drops, "vocal_entries": vocals})
    manifest = output / "manifest.json"
    manifest.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New directory for the original WAV files and manifest")
    parser.add_argument("--tracks", type=int, default=8)
    args = parser.parse_args()
    if not 3 <= args.tracks <= 40:
        parser.error("--tracks must be between 3 and 40")
    print(generate(args.output, args.tracks))


if __name__ == "__main__":
    main()
