"""Match a booth excerpt to an exact imported edit and timestamp."""
from dataclasses import dataclass
import subprocess

import numpy as np
from scipy import signal

RATE = 16000
HOP = 1600
FRAME = 2048
BANDS = 24
MIN_QUERY_RMS = 4 / 32768
TARGET_QUERY_RMS = 0.15


def describe(samples):
    """Compress ten short-time spectra per second into a room-tolerant signature."""
    samples = np.asarray(samples, dtype=np.float32)
    if samples.size < FRAME:
        return np.empty((0, BANDS), np.float32)
    frames = np.lib.stride_tricks.sliding_window_view(samples, FRAME)[::HOP]
    edges = np.rint(np.geomspace(5, 930, BANDS + 1)).astype(int)
    window = signal.windows.hann(FRAME, sym=False).astype(np.float32)
    bands = []
    for start in range(0, len(frames), 1024):
        power = np.abs(np.fft.rfft(frames[start:start + 1024] * window)) ** 2
        bands.append(np.log1p(np.add.reduceat(power[:, :edges[-1]], edges[:-1], axis=1)))
    spectrum = np.concatenate(bands).astype(np.float32)
    delta = spectrum[2:] - spectrum[:-2]
    delta /= np.maximum(np.linalg.norm(delta, axis=1, keepdims=True), 0.5)
    return delta


def read_audio(path):
    data = subprocess.run(
        ['ffmpeg', '-nostdin', '-v', 'error', '-i', str(path), '-map', '0:a:0',
         '-t', '1800', '-f', 'f32le', '-ar', str(RATE), '-ac', '1', 'pipe:1'],
        check=True, capture_output=True, timeout=200)
    return np.frombuffer(data.stdout, dtype='<f4')


@dataclass(frozen=True)
class Match:
    track_id: str
    position: float
    rate: float
    score: float


def match_excerpt(samples, references):
    samples = np.asarray(samples, dtype=np.float32)
    if samples.size < FRAME:
        return None
    samples = samples - samples.mean()
    rms = float(np.sqrt(np.mean(samples * samples)))
    if not np.isfinite(rms) or rms < MIN_QUERY_RMS:
        return None
    if rms < TARGET_QUERY_RMS:
        samples *= TARGET_QUERY_RMS / rms
    query = describe(samples)
    if len(query) < 60 or np.mean(np.linalg.norm(query, axis=1)) < 0.35:
        return None
    peaks = []
    for track_id, ref in references:
        for rate in (1., .97, 1.03, .94, 1.06):
            length = round(len(query) * rate)
            if len(ref) < length + 2:
                continue
            scaled = query if rate == 1 else signal.resample(query, length, axis=0)
            corr = signal.fftconvolve(ref, scaled[::-1], axes=0, mode='valid').sum(axis=1)
            energy = np.r_[0., np.cumsum(np.einsum('ij,ij->i', ref, ref), dtype=np.float64)]
            denominator = np.sqrt((energy[length:] - energy[:-length]).clip(0) * np.sum(scaled**2))
            score = corr / np.maximum(denominator, 1e-6)
            idx = int(np.argmax(score))
            pos = (idx * HOP + len(samples) * rate) / RATE
            peaks.append(Match(track_id, pos, rate, float(score[idx])))
            lo, hi = max(0, idx - 25), min(len(score), idx + 26)
            score[lo:hi] = -1
            alt = int(np.argmax(score))
            peaks.append(Match(track_id, (alt * HOP + len(samples) * rate) / RATE,
                               rate, float(score[alt])))
    if not peaks:
        return None
    best = max(peaks, key=lambda x: x.score)
    competitor = max((p.score for p in peaks if p.track_id != best.track_id or
                      abs(p.position - best.position) > 2.5), default=-1)
    return best if best.score >= .48 and best.score - competitor >= .075 else None
