"""Expose a Core Audio input as 16 kHz mono little-endian PCM."""

import argparse
import json
import sys

import numpy as np


SAMPLE_RATE = 16_000
READ_FRAMES = 1024


def _inputs(audio):
    return {index: info["name"] for index, info in enumerate(audio.query_devices())
            if info["max_input_channels"] > 0}


def _device_index(audio, selector):
    if selector in ("auto", "default"):
        return None
    inputs = _inputs(audio)
    number = selector.removeprefix("index:")
    if number.isdecimal():
        index = int(number)
        if index in inputs:
            return index
        raise ValueError(f"No audio input at PortAudio device index {index}.")
    matches = [index for index, name in inputs.items() if name == selector]
    if len(matches) == 1:
        return matches[0]
    if matches:
        raise ValueError(f"More than one input is named {selector!r}. Select a device index.")
    raise ValueError(f"Audio input {selector!r} is unavailable.")


def _capture(audio, selector, output, limit=None):
    device = _device_index(audio, selector)
    channels = min(2, audio.query_devices(device, kind="input")["max_input_channels"])
    if channels < 1:
        raise ValueError("The selected device has no audio input channels.")
    settings = dict(device=device, samplerate=SAMPLE_RATE, channels=channels, dtype="int16")
    audio.check_input_settings(**settings)
    with audio.RawInputStream(**settings, latency="high") as source:
        remaining = limit
        while remaining is None or remaining > 0:
            frames = READ_FRAMES if remaining is None else min(READ_FRAMES, remaining)
            pcm, overflowed = source.read(frames)
            if overflowed or len(pcm) != frames * channels * 2:
                raise RuntimeError("Audio capture lost samples. Reopen the input for a fresh passage.")
            if channels == 2:
                stereo = np.frombuffer(pcm, dtype="<i2").reshape(frames, 2)
                total = stereo.sum(axis=1, dtype=np.int32)
                pcm = (total // 2).astype("<i2").tobytes()
            output.write(pcm)
            output.flush()
            if remaining is not None:
                remaining -= frames


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="auto", help="exact input name, PortAudio index, or auto")
    parser.add_argument("--list", action="store_true", help="list inputs as JSON")
    parser.add_argument("--seconds", type=int, choices=range(1, 61), metavar="1–60",
                        help="stop after this many seconds of PCM for a test")
    args = parser.parse_args()
    try:
        import sounddevice as audio
    except (ImportError, OSError) as error:
        print(f"Mac audio capture unavailable: {error}", file=sys.stderr)
        return 1
    try:
        if args.list:
            print(json.dumps([{"index": index, "name": name} for index, name in _inputs(audio).items()]))
        else:
            limit = args.seconds * SAMPLE_RATE if args.seconds else None
            _capture(audio, args.device, sys.stdout.buffer, limit)
    except BrokenPipeError:
        return 0
    except (RuntimeError, ValueError, OSError, audio.PortAudioError) as error:
        print(f"Mac audio capture stopped: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
