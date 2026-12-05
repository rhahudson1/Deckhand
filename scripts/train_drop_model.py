"""Fit an offline drop classifier from Deckhand-readable audio and DJ annotations."""

import argparse
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from deckhand.drop import fit_drop_classifier
from deckhand.music import RATE, drop_training_features


def house_example(rng, kind):
    """Original drum, bass and riser waveforms for a reproducible baseline."""
    t = np.arange(20 * RATE) / RATE
    boundary = 10.
    after = (t >= boundary) & (t < boundary + 8)
    build = np.clip((t - (boundary - 4)) / 4, 0, 1) * (t < boundary)
    tempo = rng.uniform(106, 146)
    beat = 60 / tempo
    phase = np.mod(t - boundary + rng.uniform(0, .08), beat)
    kick = np.sin(2*np.pi*(rng.uniform(45, 68)*phase + 1.8*(1 - np.exp(-80*phase)))) * np.exp(-29*phase)
    bass = np.sin(2*np.pi*rng.uniform(48, 85)*t) * (.7 + .3*np.cos(2*np.pi*t / (2 * beat)))
    hat = rng.standard_normal(len(t)) * np.exp(-140*np.mod(phase + beat/2, beat))
    note = rng.uniform(135, 347)
    texture = .028 * sum(np.sin(2*np.pi*note*interval*t) for interval in (1, 1.25, 1.5))
    base = rng.uniform(.025, .28)
    level = base + .07*build
    if kind == "drop":
        level += after * rng.uniform(.19, .58)
    elif kind == "impact":
        level += ((t >= boundary) & (t < boundary + beat)) * .55
    elif kind == "breakdown":
        level *= np.where(after, .25, 1)
    elif kind == "fade":
        level += np.clip((t-boundary+3)/9, 0, 1) * .17
    elif kind == "riser":
        texture += .12 * build * np.sin(2*np.pi*(3*t*t + 125*t))
    elif kind == "swap":
        texture += after * .18 * np.sin(2*np.pi*rng.uniform(180, 780)*t)
    elif kind == "bassline":
        bass += after * rng.uniform(.22, .42) * np.sin(2*np.pi*55*t) / base
    audio = (texture + level*(kick + .28*bass + .11*hat)) * rng.uniform(.4, .95)
    return audio.astype("f4"), boundary


KINDS = ("drop", "impact", "breakdown", "fade", "riser", "swap", "bassline", "steady")


def examples_from_synth(seed, each):
    rng = np.random.default_rng(seed)
    for kind in KINDS:
        for _ in range(each):
            audio, at = house_example(rng, kind)
            yield drop_training_features(audio, at), int(kind == "drop")


def examples_from_manifest(path):
    """Read times in seconds relative to the exact audio file in each entry."""
    data = json.loads(path.read_text(encoding="utf-8"))
    for track in data:
        audio = (path.parent / track["audio"]).resolve(strict=True)
        for label, field in enumerate(("not_drops", "drops")):
            for timestamp in track[field]:
                timestamp = float(timestamp)
                start = max(0, int(timestamp) - 9)
                decoded = subprocess.run(
                    ["ffmpeg", "-nostdin", "-v", "error", "-ss", str(start), "-i", str(audio),
                     "-map", "0:a:0", "-t", "19", "-ac", "1", "-ar", str(RATE), "-f", "f32le", "pipe:1"],
                    capture_output=True, check=True, timeout=40,
                )
                samples = np.frombuffer(decoded.stdout, dtype="<f4")
                features = drop_training_features(samples, timestamp - start)
                if features is None:
                    raise ValueError(f"{audio.name} has insufficient context around {timestamp}s")
                yield features, label


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--manifest", type=Path, help="JSON array of {audio, drops, not_drops}")
    source.add_argument("--synthetic", action="store_true", help="Reproduce the original teaching baseline")
    parser.add_argument("--output", type=Path, required=True, help="Write a drop-classifier.json model")
    args = parser.parse_args()
    if args.synthetic:
        features, labels = zip(*examples_from_synth(seed=442, each=36))
        training = "Synthetic house baseline"
    else:
        features, labels = zip(*examples_from_manifest(args.manifest))
        training = "DJ-labeled recordings"
    model = fit_drop_classifier(features, labels, training)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=args.output.parent, delete=False, encoding="utf-8") as staged:
        json.dump(model.as_dict(), staged, indent=2)
        staged.write("\n")
    Path(staged.name).replace(args.output)
    print(f"Saved {training.lower()} drop model trained with {sum(labels)} drops and {len(labels)-sum(labels)} controls.")


if __name__ == "__main__":
    main()
