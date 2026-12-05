"""Track a rhythmic pulse and estimate bar phase for four-beat dance music."""

from bisect import bisect_left, bisect_right
import math

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy import fft, ndimage, signal


SAMPLE_RATE = 16_000
HOP = 160
FRAMES_PER_SECOND = SAMPLE_RATE / HOP
FFT_SIZE = 512
HANN = np.hanning(FFT_SIZE).astype(np.float32)
BAND_STARTS = (1, 6, 13, 28, 56, 112)
MIN_BPM = 68
MAX_BPM = 190
MIN_SECONDS = 6
CORE_FRAMES = 800
CONTEXT_FRAMES = 300


def _rhythm_features(samples):
    padded = np.pad(samples, FFT_SIZE // 2)
    frames = sliding_window_view(padded, FFT_SIZE)[::HOP]
    spectra = []
    harmony = []
    for start in range(0, len(frames), 2048):
        amplitude = np.abs(fft.rfft(frames[start:start + 2048] * HANN, axis=1))
        power = amplitude ** 2
        spectra.append(np.add.reduceat(power, BAND_STARTS, axis=1))
        harmony.append(power[:, 2:25].copy())
    return np.concatenate(spectra), np.concatenate(harmony)


def _activity(spectrum):
    floor = np.maximum(np.percentile(spectrum, 90, axis=0) * .04, 1.e-11)
    level = np.log1p(spectrum / floor)
    rises = np.maximum(0., np.diff(level, axis=0, prepend=level[:1]))
    dynamic = np.maximum(np.percentile(rises, 95, axis=0), rises.max(axis=0) * .1)
    normalized = np.minimum(5., rises / np.maximum(dynamic, .25))
    onset = .62 * normalized[:, 0] + .38 * normalized[:, 1:].mean(axis=1)
    return ndimage.gaussian_filter1d(onset, .85)


def _period(onset, bpm_hint):
    centered = onset - onset.mean()
    corr = signal.fftconvolve(centered, centered[::-1], mode="full")[len(onset)-1:]
    if corr[0] < 1.e-5:
        return None
    corr /= corr[0]
    lower = math.ceil(60 * FRAMES_PER_SECOND / MAX_BPM)
    upper = math.floor(60 * FRAMES_PER_SECOND / MIN_BPM)
    lags = signal.find_peaks(corr[lower-1:upper+2])[0] + lower - 1
    if not len(lags):
        return None
    bpms = 60 * FRAMES_PER_SECOND / lags
    prior = np.exp(-.6 * np.log2(bpms / (bpm_hint or 124.)) ** 2)
    score = prior * (.79 * corr[lags] + .21 * corr[2 * lags])
    lag = int(lags[np.argmax(score)])
    if corr[lag] < .17:
        return None
    left, peak, right = corr[lag-1:lag+2]
    curvature = left - 2 * peak + right
    offset = .5 * (left - right) / curvature if curvature < -1.e-8 else 0.
    return lag + float(np.clip(offset, -.5, .5)), float(peak)


def _nearby_onsets(onset, proposed, period):
    radius = max(2, round(period * .19))
    offsets = np.arange(-radius, radius + 1)
    frames = np.rint(proposed).astype(int)[:, None] + offsets
    window = (frames >= 0) & (frames < len(onset))
    frames = np.clip(frames, 0, len(onset) - 1)
    closeness = np.exp(-.5 * (offsets / max(1., radius * .7)) ** 2)
    strength = np.where(window, onset[frames] * closeness, 0.)
    chosen = frames[np.arange(len(proposed)), strength.argmax(axis=1)]
    floor = max(.06, np.percentile(onset, 92) * .6, float(onset.max()) * .14)
    return chosen, onset[chosen] >= floor


def _fit_window(onset, bpm_hint):
    if len(onset) < MIN_SECONDS * FRAMES_PER_SECOND:
        return None
    estimate = _period(onset, bpm_hint)
    if estimate is None:
        return None
    period, periodicity = estimate
    samples_per_phase = max(24, round(period))
    shape = np.remainder(np.arange(len(onset)) / period, 1.) * samples_per_phase
    folded = np.bincount(shape.astype(int), weights=onset, minlength=samples_per_phase)
    folded = ndimage.gaussian_filter1d(folded, 1.25, mode="wrap")
    phase = (int(np.argmax(folded)) + .5) * period / samples_per_phase
    indexes = np.arange(-1, math.ceil(len(onset) / period) + 1)
    proposed = phase + period * indexes
    attacks, supported = _nearby_onsets(onset, proposed, period)
    inside = (proposed >= 0) & (proposed < len(onset))
    inliers = supported & inside
    if np.count_nonzero(inliers) < 6 or np.mean(supported[inside]) < .55:
        return None
    fit_period, intercept = np.polyfit(indexes[inliers], attacks[inliers], 1)
    if abs(fit_period / period - 1.) <= .06:
        period = float(fit_period)
        proposed = intercept + period * indexes
    attacks, supported = _nearby_onsets(onset, proposed, period)
    inside = (proposed >= 0) & (proposed < len(onset))
    support = float(np.mean(supported[inside]))
    if support < .55:
        return None
    offsets = np.where(supported, attacks - proposed, 0.)
    offsets = ndimage.median_filter(offsets, 3, mode="nearest")
    supported_indexes = np.flatnonzero(supported & inside)
    nearby = np.min(np.abs(np.arange(len(proposed))[:, None] - supported_indexes), axis=1)
    inside &= (nearby <= 1) & (indexes >= indexes[supported_indexes[0]]) & (indexes <= indexes[supported_indexes[-1]])
    confidence = .52 * periodicity + .48 * support
    return proposed[inside] + .6 * offsets[inside] + 1., period, confidence


def _phase_evidence(values, floor):
    scale = float(np.percentile(values, 80))
    if scale <= floor:
        return None
    bars = values[:len(values)//4 * 4].reshape(-1, 4)
    scores = bars / np.maximum(np.mean(bars, axis=1, keepdims=True), scale * .25)
    phase_scores = np.median(scores, axis=0)
    order = np.argsort(phase_scores)
    winner = int(order[-1])
    separation = float(phase_scores[winner] - phase_scores[order[-2]])
    winners = np.sort(scores, axis=1)
    wins = (np.argmax(scores, axis=1) == winner) & (winners[:, -1] - winners[:, -2] > .12)
    agreement = float(np.mean(wins))
    if separation < .24 or agreement < .6:
        return None
    return winner, min(1., agreement * (.5 + separation / 2))


def _bar_phase(beats, spectrum, harmony):
    """Return observed first beats if accents or harmonic changes support a bar."""
    if len(beats) < 12:
        return np.empty(0), 0.
    frames = np.clip(np.rint(beats).astype(int), 0, len(spectrum) - 1)
    offsets = np.arange(1, 11)
    attack = np.minimum(frames[:, None] + offsets, len(spectrum) - 1)
    energy = np.sqrt(spectrum[attack, :3].mean(axis=1))
    change = np.linalg.norm(np.diff(energy, axis=0, prepend=energy[:1]), axis=1)
    accent = _phase_evidence(energy[:, 0] + .30 * change, 1.e-7)
    intervals = np.diff(beats, append=beats[-1] + np.median(np.diff(beats)))
    between = beats[:, None] + intervals[:, None] * np.linspace(.36, .83, 10)
    after = np.clip(np.rint(between).astype(int), 0, len(harmony) - 1)
    profiles = np.sqrt(harmony[after].mean(axis=1))
    profiles /= np.maximum(np.linalg.norm(profiles, axis=1, keepdims=True), 1.e-9)
    harmonic_change = np.linalg.norm(np.diff(profiles, axis=0, prepend=profiles[:1]), axis=1)
    harmonic = _phase_evidence(harmonic_change, .025)
    if accent and harmonic and accent[0] != harmonic[0]:
        return np.empty(0), 0.
    evidence = harmonic or accent
    return (beats[evidence[0]::4], evidence[1]) if evidence else (np.empty(0), 0.)


def build_beat_grid(samples, bpm_hint=None):
    """Build a compact JSON grid from a library file or a recent 16 kHz excerpt."""
    samples = np.asarray(samples, dtype=np.float32)
    if len(samples) < SAMPLE_RATE * MIN_SECONDS:
        return None
    rms = float(np.std(samples))
    if not math.isfinite(rms) or rms < 4. / 32768:
        return None
    if bpm_hint is not None and not MIN_BPM <= bpm_hint <= MAX_BPM:
        bpm_hint = None
    spectrum, harmony = _rhythm_features(samples)
    onset = _activity(spectrum)
    beat_frames = []
    estimates = []
    for start in range(0, len(onset), CORE_FRAMES):
        end = min(len(onset), start + CORE_FRAMES)
        left, right = max(0, start - CONTEXT_FRAMES), min(len(onset), end + CONTEXT_FRAMES)
        if right - left < CORE_FRAMES:
            left, right = max(0, right - CORE_FRAMES), min(len(onset), left + CORE_FRAMES)
        window = _fit_window(onset[left:right], bpm_hint)
        if window is None:
            continue
        beats, period, confidence = window
        beats += left
        for beat in beats[(beats >= start) & (beats < end)]:
            if not beat_frames or beat - beat_frames[-1] >= period * .58:
                beat_frames.append(float(beat))
        estimates.append((period, confidence))
    if len(beat_frames) < 6:
        return None
    beats = np.asarray(beat_frames)
    period, confidence = np.median(estimates, axis=0)
    downbeats = []
    downbeat_scores = []
    gaps = np.flatnonzero(np.diff(beats) > period * 1.6) + 1
    for segment in np.split(beats, gaps):
        bars, certainty = _bar_phase(segment, spectrum, harmony)
        downbeats.extend(float(value) for value in bars)
        if bars.size:
            downbeat_scores.append(certainty)
    return {
        "times": [round(beat / FRAMES_PER_SECOND, 4) for beat in beat_frames],
        "downbeats": [round(beat / FRAMES_PER_SECOND, 4) for beat in downbeats],
        "bpm": round(float(60 * FRAMES_PER_SECOND / period), 2),
        "confidence": round(float(confidence), 3),
        "downbeat_confidence": round(float(np.mean(downbeat_scores)), 3) if downbeat_scores else 0.,
        "duration": len(samples) / SAMPLE_RATE,
    }


def beat_state(grid, position, rate=1., source="file"):
    """Evaluate beat and bar phase at a file or capture-window position in seconds."""
    if not grid or rate <= 0 or not math.isfinite(position):
        return None
    beats = grid["times"]
    if position < beats[0] or (source == "file" and position > grid["duration"]):
        return None
    beat_index = bisect_right(beats, position) - 1
    anchor = beats[beat_index]
    typical_period = 60. / grid["bpm"]
    if beat_index + 1 < len(beats):
        period = beats[beat_index+1] - anchor
        if not typical_period * .55 <= period <= typical_period * 1.5:
            return None
        elapsed = position - anchor
    else:
        recent = np.diff(beats[-5:])
        period = float(np.median(recent))
        elapsed = position - anchor
        live_projection = source == "live" and grid["duration"] - anchor <= 1.1
        limit = grid["duration"] + 5. - anchor if live_projection else period
        if elapsed >= limit:
            return None
        extra_beats = int(elapsed / period)
        beat_index += extra_beats
        elapsed -= extra_beats * period
    beat_in_bar, downbeat_in, file_bar = None, None, None
    downbeats = grid["downbeats"]
    bar_index = bisect_right(downbeats, anchor)
    if bar_index:
        first_beat = bisect_left(beats, downbeats[bar_index - 1])
        num_beats = beat_index - first_beat
        anchored_bar = anchor - beats[first_beat] <= 3.5 * typical_period
        if anchored_bar and (0 <= num_beats < 4 or source == "live"):
            beat_in_bar = num_beats % 4 + 1
            if source == "file":
                file_bar = first_beat // 4 + 1
            if bar_index < len(downbeats) and bisect_left(beats, downbeats[bar_index]) - first_beat == 4:
                downbeat_in = (downbeats[bar_index] - position) / rate
            elif source == "live":
                downbeat_in = ((5 - beat_in_bar) * period - elapsed) / rate
    return {
        "bpm": round(60. * rate / period, 1),
        "phase": round(min(.9999, elapsed / period), 4),
        "period": round(period / rate, 4),
        "next_in": round((period - elapsed) / rate, 4),
        "beat_in_bar": beat_in_bar,
        "bar": file_bar,
        "downbeat_in": round(max(0., downbeat_in), 4) if downbeat_in is not None else None,
        "confidence": grid["confidence"],
        "downbeat_confidence": grid["downbeat_confidence"] if beat_in_bar is not None else 0.,
        "source": source,
    }
