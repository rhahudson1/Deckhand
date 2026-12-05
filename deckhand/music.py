"""On-device analysis for 16 kHz mono live audio and complete library files."""

import json
import logging
import os
import subprocess
import tempfile
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy import fft, signal

from .cue_model import CUE_LABELS, MODEL_FILENAME, STEP_SECONDS, CueModel, cue_feature_timeline
from .drop import CONTEXT_SECONDS, DropClassifier, drop_features


RATE = 16_000
HOP = 256
PATCH = 128
PATCH_HOP = 62
MODEL = "discogs-effnet-bsdynamic-1"
VOICE = "voice_instrumental-discogs-effnet-1"
HAPPY = "mood_happy-discogs-effnet-1"
MOOD_HEADS = {
    "happy": HAPPY,
    "aggressive": "mood_aggressive-discogs-effnet-1",
    "party": "mood_party-discogs-effnet-1",
    "relaxed": "mood_relaxed-discogs-effnet-1",
    "sad": "mood_sad-discogs-effnet-1",
    "moodtheme": "mtg_jamendo_moodtheme-discogs-effnet-1",
}
MOOD_THEME_LABELS = frozenset({
    "calm", "dark", "deep", "dramatic", "dream", "emotional", "energetic", "epic", "groovy",
    "heavy", "hopeful", "meditative", "melancholic", "melodic", "powerful", "retro", "romantic",
    "sexy", "soft", "upbeat", "uplifting",
})
SESSION_NAMES = {"base": MODEL, "voice": VOICE, "skey": "skey", **MOOD_HEADS}
LOG = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def _mel_filters() -> np.ndarray:
    log_step = np.log(6.4) / 27.0
    top_mel = 15 + np.log((RATE / 2) / 1000.0) / log_step
    mels = np.linspace(0, top_mel, 98)
    edges = np.where(mels < 15, mels * 200 / 3, 1000 * np.exp((mels - 15) * log_step))
    frequencies = fft.rfftfreq(512, 1 / RATE)[:, None]
    rising = (frequencies - edges[:-2]) / (edges[1:-1] - edges[:-2])
    falling = (edges[2:] - frequencies) / (edges[2:] - edges[1:-1])
    return (np.maximum(0, np.minimum(rising, falling)) * 2 / (edges[2:] - edges[:-2])).astype("f4")


def _power_frames(samples: np.ndarray) -> np.ndarray:
    padded = np.pad(samples, (HOP, HOP))
    frames = sliding_window_view(padded, 512)[::HOP]
    windowed = frames * np.hanning(512).astype("f4")
    return np.abs(fft.rfft(windowed, axis=1)) ** 2


def _log_mel(power: np.ndarray) -> np.ndarray:
    return np.log10(1.0 + 10_000.0 * (power @ _mel_filters()))


def _tempo(mel: np.ndarray) -> float | None:
    if len(mel) < 4 * RATE / HOP:
        return None
    flux = np.maximum(0, np.diff(mel, axis=0)).mean(axis=1)
    flux -= np.mean(flux)
    corr = signal.correlate(flux, flux, mode="full", method="fft")[len(flux) - 1:]
    if corr[0] < 1e-6:
        return None
    lo = round(60 * RATE / HOP / 185)
    hi = round(60 * RATE / HOP / 70)
    peaks = signal.find_peaks(corr[lo - 1:hi + 2])[0] + lo - 1
    if not len(peaks):
        return None
    weight = np.exp(-0.25 * np.log2((60 * RATE / HOP / peaks) / 125) ** 2)
    lag = peaks[np.argmax(corr[peaks] * weight)]
    if corr[lag] < 0.16 * corr[0]:
        return None
    left, center, right = corr[lag - 1:lag + 2]
    curvature = left - 2 * center + right
    fraction = 0.5 * (left - right) / curvature if abs(curvature) > 1e-8 else 0.0
    return round(float(60 * RATE / HOP / (lag + np.clip(fraction, -0.5, 0.5))), 1)


def _key(samples: np.ndarray) -> str | None:
    size = 4096
    if len(samples) < size * 2:
        return None
    frames = sliding_window_view(samples, size)[::size]
    spectrum = np.mean(np.abs(fft.rfft(frames * np.hanning(size), axis=1)), axis=0)
    peaks = signal.find_peaks(spectrum, height=np.max(spectrum) * 0.055)[0]
    peaks = peaks[(peaks * RATE / size >= 50) & (peaks * RATE / size <= 3500)]
    if len(peaks) < 3:
        return None
    a, b, c = np.log(np.maximum(1e-9, [spectrum[peaks - 1], spectrum[peaks], spectrum[peaks + 1]]))
    delta = np.clip((a - c) / np.minimum(-1e-9, 2 * (a - 2 * b + c)), -0.5, 0.5)
    midi = np.rint(69 + 12 * np.log2((peaks + delta) * RATE / size / 440)).astype(int)
    chroma = np.bincount(midi % 12, weights=np.sqrt(spectrum[peaks]), minlength=12)
    if np.count_nonzero(chroma) < 3:
        return None
    profiles = (
        ("major", [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88]),
        ("minor", [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17]),
    )
    names = "C Db D Eb E F Gb G Ab A Bb B".split()
    scores = []
    for mode, profile in profiles:
        for root, note in enumerate(names):
            score = np.corrcoef(chroma, np.roll(profile, root))[0, 1]
            scores.append((score, f"{note} {mode}"))
    best, second = sorted(scores, reverse=True)[:2]
    return best[1] if best[0] >= 0.48 and best[0] - second[0] >= 0.025 else None


def _energy(samples: np.ndarray) -> float:
    rms = np.sqrt(np.mean(samples ** 2))
    return round(float(np.clip((20 * np.log10(max(rms, 1e-8)) + 50) / 46, 0, 1)), 3)


def _dynamics(power):
    """Relative low-end and attack measurements preserve changes of microphone gain."""
    total = power.sum(axis=1)
    bass = power[:, 1:6].sum(axis=1)
    active = total > max(1e-8, total.max() * 1e-4)
    floor = max(1e-15, total.max() * 1e-5)
    rises = np.maximum(0, np.diff(10 * np.log10(total + floor), prepend=10 * np.log10(total[0] + floor)))
    ratio = float(bass[active].sum() / total[active].sum()) if np.any(active) else 0.0
    attack = float(np.percentile(rises[active], 97)) if np.any(active) else 0.0
    drive = np.clip(0.62 * np.sqrt(ratio) + 0.38 * min(attack / 7.0, 1), 0, 1)
    return round(float(drive), 3), bass, rises


def _rhythm_context(bass, attacks, sample_count):
    for start in range(0, sample_count, RATE):
        frames = slice(start // HOP, min(len(bass), (start + RATE) // HOP))
        bass_frames = bass[frames]
        low, high = np.percentile(10 * np.log10(1e-12 + bass_frames), (35, 92))
        yield (start / RATE, float(10 * np.log10(1e-12 + bass_frames.mean())),
               float(np.percentile(attacks[frames], 97)), float(min(45, high - low)))


def drop_training_features(samples, timestamp):
    """Extract the same feature context used at import for a labeled event."""
    _, bass, attacks = _dynamics(_power_frames(samples))
    return drop_features(list(_rhythm_context(bass, attacks, len(samples))), timestamp)


def _unit(vector) -> list[float]:
    length = np.linalg.norm(vector)
    return (vector / length).astype("f4").tolist() if length > 1e-8 else []


def _empty() -> dict:
    return {"bpm": None, "key": None, "energy": 0.0, "styles": [], "genres": [], "embedding": [],
            "key_source": None, "vocal": None, "mood": None, "moods": [], "mood_scores": {},
            "happy_probability": None, "model": None}


def _set_moods(result, scores):
    result["mood_scores"] = {name: round(float(value), 3) for name, value in scores.items()
                             if np.isfinite(value)}
    result["happy_probability"] = result["mood_scores"].get("Happy")
    candidates = []
    for name, value in result["mood_scores"].items():
        cutoff = 0.12 if name.casefold() in MOOD_THEME_LABELS else 0.65
        if value >= cutoff:
            candidates.append(((value - cutoff) / (1 - cutoff), name))
    labels = [name for _, name in sorted(candidates, reverse=True)[:4]]
    result["moods"] = labels
    result["mood"] = labels[0] if labels else None


class MusicAnalyzer:
    def __init__(self, model_dir: Path):
        self.model_dir = Path(model_dir)
        self.base = None
        self.voice = None
        self.mood_columns = {}
        self.drop_classifier = None
        self.cue_model = None
        try:
            self.cue_model = CueModel.load(self.model_dir / MODEL_FILENAME)
        except FileNotFoundError:
            pass
        except (ValueError, KeyError, TypeError, OSError) as error:
            LOG.warning("Could not load the temporal cue model: %s", error)
        custom_drop = self.model_dir / "drop-classifier.json"
        bundled_drop = Path(__file__).with_name("drop-classifier.json")
        for weights in (custom_drop, bundled_drop):
            try:
                self.drop_classifier = DropClassifier.load(weights)
                break
            except FileNotFoundError:
                pass
            except (ValueError, KeyError, TypeError, OSError) as error:
                LOG.warning("Could not load the drop classifier: %s", error)
        for name in MOOD_HEADS:
            setattr(self, name, None)
        self.skey = None
        self.key_labels = []
        self.provider = None
        self.model_error = None
        self.styles: list[str] = []
        self.genres: list[str] = []
        if not (self.model_dir / f"{MODEL}.onnx").is_file():
            self.model_error = "Discogs-EffNet weights are not installed"
            return
        try:
            import onnxruntime as ort

            options = ort.SessionOptions()
            options.intra_op_num_threads = 2
            options.inter_op_num_threads = 1
            providers = ["CPUExecutionProvider"]
            requested = os.environ.get("DECKHAND_ORT_PROVIDER")
            if requested and requested != providers[0] and requested in ort.get_available_providers():
                providers.insert(0, requested)

            def load(name, cpu_only=False):
                graph = str(self.model_dir / f"{name}.onnx")
                if len(providers) > 1 and not cpu_only:
                    try:
                        return ort.InferenceSession(graph, options, providers=providers)
                    except Exception as error:
                        LOG.warning("Could not open %s on %s: %s; using CPU", name, requested, error)
                return ort.InferenceSession(graph, options, providers=["CPUExecutionProvider"])

            self._load_session = load
            classes = json.loads((self.model_dir / f"{MODEL}.json").read_text())["classes"]
            if len(classes) != 400:
                raise ValueError("The Discogs style taxonomy must contain 400 labels")
            self.styles = [entry.rsplit("---", 1)[-1] for entry in classes]
            self.genres = [entry.split("---", 1)[0] for entry in classes]
            engine = os.environ.get("DECKHAND_TRT_ENGINE")
            self.base = load(MODEL, cpu_only=bool(engine))
            self.provider = self.base.get_providers()[0]
            if engine:
                try:
                    from .trt import TensorRTSession
                    self.base = TensorRTSession(Path(engine).expanduser(), self.base)
                    self.provider = "TensorRT pending first inference"
                except Exception as error:
                    LOG.warning("Native TensorRT unavailable, continuing with CPU: %s", error)
            if (self.model_dir / f"{VOICE}.onnx").is_file():
                try:
                    self.voice = load(VOICE, cpu_only=True)
                except Exception as error:
                    LOG.warning("Could not load %s: %s", VOICE, error)
            for attr, name in MOOD_HEADS.items():
                if (self.model_dir / f"{name}.onnx").is_file():
                    try:
                        labels = json.loads((self.model_dir / f"{name}.json").read_text())["classes"]
                        wanted = MOOD_THEME_LABELS if attr == "moodtheme" else {attr}
                        columns = [(index, label.capitalize()) for index, label in enumerate(labels)
                                   if label in wanted]
                        if len(columns) != len(wanted):
                            raise ValueError("Mood metadata does not contain the expected labels")
                        setattr(self, attr, load(name, cpu_only=True))
                        self.mood_columns[attr] = columns
                    except Exception as error:
                        LOG.warning("Could not load %s: %s", name, error)
            if (self.model_dir / "skey.onnx").is_file():
                try:
                    config = json.loads((self.model_dir / "skey-config.json").read_text())
                    if config["sampleRate"] != 22050 or len(config["keyMap"]) != 24:
                        raise ValueError("Unexpected S-KEY input contract")
                    self.key_labels = []
                    flat_names = {"C#": "Db", "D#": "Eb", "F#": "Gb", "G#": "Ab", "A#": "Bb"}
                    for label in config["keyMap"]:
                        pitch, mode = label.split()
                        self.key_labels.append(f"{flat_names.get(pitch, pitch)} {mode.lower()}")
                    self.skey = load("skey")
                except Exception as error:
                    LOG.warning("Could not load the learned key estimator: %s", error)
        except Exception as error:
            self.model_error = str(error)
            LOG.warning("Music model unavailable: %s", error)

    @property
    def cue_model_version(self):
        return self.cue_model.version if self.cue_model is not None else "baseline"

    @property
    def model_status(self) -> str:
        if self.base is None:
            return self.model_error or "Music model unavailable"
        return f"Discogs-EffNet ready ({self.provider})"

    def _run(self, name, outputs, inputs):
        session = getattr(self, name)
        if session is None:
            return None
        try:
            result = session.run(outputs, inputs)
            if name == "base" and session is self.base and session.get_providers()[0] == "NativeTensorRT":
                self.provider = "NativeTensorRT"
            return result
        except Exception as error:
            if session.get_providers()[0] != "CPUExecutionProvider":
                try:
                    if session.get_providers()[0] == "NativeTensorRT":
                        cpu = session.reference
                        session.close()
                    else:
                        cpu = self._load_session(SESSION_NAMES[name], cpu_only=True)
                    result = cpu.run(outputs, inputs)
                    setattr(self, name, cpu)
                    if name == "base":
                        self.provider = "CPUExecutionProvider"
                    LOG.warning("Recovered %s inference using the CPU after %s", name, error)
                    return result
                except Exception as cpu_error:
                    error = cpu_error
            LOG.warning("Disabling failed %s model: %s", name, error)
            setattr(self, name, None)
            if name == "base":
                self.model_error = str(error)
            return None

    def _passage_key(self, samples):
        probs = None
        if self.skey is not None and len(samples) >= 4 * RATE:
            audio = signal.resample_poly(samples, 441, 320)
            audio /= max(float(np.abs(audio).max()), 1e-8)
            prediction = self._run("skey", ["probs"], {"audio": audio[None, :].astype("f4")})
            if prediction is not None:
                probs = prediction[0]
                first, second = np.argsort(probs)[-2:][::-1]
                if np.isfinite(probs).all() and probs[first] - probs[second] >= 0.006:
                    return self.key_labels[first], "S-KEY", probs
        label = _key(samples)
        return label, "chroma DSP" if label else None, probs

    def _clip(self, samples: np.ndarray, detailed=False):
        result = _empty()
        detail = {"voices": [], "sound": [], "rhythm": [], "key_probs": None}
        if not len(samples) or np.max(np.abs(samples)) < 1e-4:
            return result, detail
        power = _power_frames(samples)
        mel = _log_mel(power)
        result["energy"], bass, attacks = _dynamics(power)
        if detailed:
            detail["rhythm"].extend(_rhythm_context(bass, attacks, len(samples)))
        result["bpm"] = _tempo(mel)
        result["key"], result["key_source"], detail["key_probs"] = self._passage_key(samples)
        if self.base is None or len(mel) < PATCH:
            return result, detail
        patches = sliding_window_view(mel, PATCH, axis=0)[::PATCH_HOP].swapaxes(1, 2)
        activations, embeddings, vocals = [], [], []
        for start in range(0, len(patches), 4):
            batch = np.ascontiguousarray(patches[start:start + 4], dtype="f4")
            inferred = self._run("base", ["activations", "embeddings"], {"melspectrogram": batch})
            if inferred is None:
                return result, detail
            scores, vectors = inferred
            activations.extend(scores)
            embeddings.extend(vectors)
            voice = self._run("voice", ["activations"], {"embeddings": vectors})
            if voice is not None:
                vocals.extend(voice[0][:, 1])
        probabilities = np.mean(activations, axis=0)
        active_styles = [i for i in np.argsort(probabilities)[::-1][:3] if probabilities[i] >= 0.08]
        result["styles"] = list(dict.fromkeys(self.styles[i] for i in active_styles))
        result["genres"] = list(dict.fromkeys(self.genres[i] for i in active_styles))
        result["embedding"] = _unit(np.mean(embeddings, axis=0))
        result["model"] = MODEL
        result["model_provider"] = self.provider
        if self.provider == "NativeTensorRT":
            result["gpu_batches"] = getattr(self.base, "runs", 0)
        mood_scores = {}
        mood_inputs = {"embeddings": np.ascontiguousarray(embeddings, dtype="f4")}
        for head, columns in self.mood_columns.items():
            predicted = self._run(head, ["activations"], mood_inputs)
            if predicted is not None:
                means = predicted[0].mean(axis=0)
                mood_scores.update({label: means[index] for index, label in columns})
        _set_moods(result, mood_scores)
        if vocals:
            result["vocal"] = round(float(np.mean(vocals)), 3)
        if detailed:
            centers = (np.arange(len(embeddings)) * PATCH_HOP + PATCH / 2) * HOP / RATE
            detail["voices"] = list(zip(centers, vocals))
            detail["sound"] = list(zip(centers, embeddings))
        return result, detail

    def analyze(self, samples: np.ndarray) -> dict:
        """Analyze a short live passage of normalized mono float samples at 16 kHz."""
        samples = np.asarray(samples, dtype="f4")
        if samples.ndim != 1:
            raise ValueError("MusicAnalyzer expects one channel at 16 kHz")
        if not np.isfinite(samples).all():
            raise ValueError("Audio samples must be finite")
        return self._clip(samples)[0]

    def analyze_file(self, path: Path) -> dict:
        """Decode in bounded blocks. Only summary features and cue times survive."""
        result, _ = self._analyze_file(path)
        return result

    def cue_training_data(self, path: Path):
        """Return features and the unmodified booth baseline for the same recording."""
        result, (times, features) = self._analyze_file(path, collect_cue_data=True)
        return result["duration"], times, features, result["cues"]

    def _analyze_file(self, path: Path, collect_cue_data=False):
        path = Path(path).resolve(strict=True)
        command = ["ffmpeg", "-nostdin", "-v", "error", "-i", str(path), "-map", "0:a:0",
                   "-ac", "1", "-ar", str(RATE), "-f", "f32le", "pipe:1"]
        parts, levels, voices, sound, rhythm = [], [], [], [], []
        count = 0
        key_evidence = np.zeros(24)
        key_samples = 0
        with tempfile.TemporaryFile() as errors, subprocess.Popen(
            command, stdout=subprocess.PIPE, stderr=errors
        ) as process:
            try:
                while raw := process.stdout.read(16 * RATE * 4):
                    samples = np.frombuffer(raw, dtype="<f4")
                    offset = count / RATE
                    features, detail = self._clip(samples, detailed=True)
                    parts.append((len(samples), features))
                    if detail["key_probs"] is not None and np.isfinite(detail["key_probs"]).all():
                        key_evidence += detail["key_probs"] * len(samples)
                        key_samples += len(samples)
                    voices.extend((offset + t, p) for t, p in detail["voices"])
                    sound.extend((offset + t, vector) for t, vector in detail["sound"])
                    rhythm.extend((offset + t, db, rise, pulse) for t, db, rise, pulse in detail["rhythm"])
                    for start in range(0, len(samples), RATE):
                        levels.append(_energy(samples[start:start + RATE]))
                    count += len(samples)
            finally:
                process.stdout.close()
            if process.wait() != 0:
                errors.seek(0)
                raise ValueError(f"Unable to decode {path.name}: {errors.read(1024).decode(errors='replace')}")
        if count == 0:
            raise ValueError(f"No audio samples in {path.name}")
        result = _summarize(parts)
        if key_samples:
            first, second = np.argsort(key_evidence)[-2:][::-1]
            if (key_evidence[first] - key_evidence[second]) / key_samples >= 0.003:
                result.update(key=self.key_labels[first], key_source="S-KEY")
        duration = round(count / RATE, 3)
        cues = _cues(levels, voices, sound, rhythm, self.drop_classifier)
        cue_data = None
        drop_model = self.drop_classifier.training if self.drop_classifier else None
        if self.cue_model is not None or collect_cue_data:
            cue_data = cue_feature_timeline(sound, voices, rhythm, duration)
            if self.cue_model is not None and not collect_cue_data and len(cue_data[0]):
                cues = _with_learned_cues(cues, self.cue_model, *cue_data)
                drop_model = self.cue_model.label_source
                result["cue_model"] = self.cue_model.version
        result.update(duration=duration, cues=cues, sections=_sections(cues, duration), drop_model=drop_model)
        return result, cue_data


def _summarize(parts: list) -> dict:
    result = _empty()
    beats = [f["bpm"] for _, f in parts if f["bpm"] is not None]
    result["bpm"] = round(float(np.median(beats)), 1) if beats else None
    keys, key_sources, styles, genres = Counter(), Counter(), Counter(), Counter()
    mood_totals, mood_samples = Counter(), Counter()
    vectors = []
    for size, features in parts:
        if features["key"]:
            keys[features["key"]] += size
            key_sources[features["key"], features["key_source"]] += size
        for rank, name in enumerate(features["styles"]):
            styles[name] += size / (rank + 1)
        for rank, name in enumerate(features["genres"]):
            genres[name] += size / (rank + 1)
        if features["embedding"]:
            vectors.append(np.asarray(features["embedding"]) * size)
            result["model"] = features["model"]
        for name, score in features["mood_scores"].items():
            mood_totals[name] += score * size
            mood_samples[name] += size
    result["key"] = keys.most_common(1)[0][0] if keys else None
    if result["key"]:
        result["key_source"] = max((n, source) for (label, source), n in key_sources.items() if label == result["key"])[1]
    result["styles"] = [name for name, _ in styles.most_common(3)]
    result["genres"] = [name for name, _ in genres.most_common(3)]
    result["embedding"] = _unit(np.sum(vectors, axis=0)) if vectors else []
    for field in ("energy", "vocal"):
        values = [(size, f[field]) for size, f in parts if f[field] is not None]
        if values:
            result[field] = round(sum(n * value for n, value in values) / sum(n for n, _ in values), 3)
    _set_moods(result, {name: value / mood_samples[name] for name, value in mood_totals.items()})
    return result


def _section_cues(sound, rhythm, allow_heuristic_drop=True):
    """Score changes between adjacent groups of four learned sound embeddings."""
    if len(sound) < 10:
        return []
    times = np.asarray([t for t, _ in sound])
    vectors = np.stack([v for _, v in sound])
    vectors = vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-8)
    bank = np.vstack([np.zeros(vectors.shape[1]), np.cumsum(vectors, axis=0)])
    pre = bank[4:-4] - bank[:-8]
    post = bank[8:] - bank[4:-4]
    similarity = (pre * post).sum(axis=1) / np.maximum(np.linalg.norm(pre, axis=1) * np.linalg.norm(post, axis=1), 1e-8)
    novelty = np.pad(1 - np.clip(similarity, -1, 1), (4, 3))
    moments = []
    beat_data = np.asarray(rhythm)
    for peak in signal.find_peaks(novelty, height=0.15, prominence=0.075, distance=8)[0]:
        if times[peak + 3] - times[peak - 4] > 10:
            continue
        boundary = float((times[peak - 1] + times[peak]) / 2)
        cue = {"time": round(boundary, 2), "kind": "section", "label": "Likely section change", "source": "model"}
        if len(beat_data) and allow_heuristic_drop:
            candidates = []
            for idx in np.flatnonzero(np.abs(beat_data[:, 0] - boundary) <= 2):
                if idx < 3 or idx + 3 > len(beat_data):
                    continue
                before, after = beat_data[idx-3:idx], beat_data[idx:idx+3]
                bass_gain = np.median(after[:, 1]) - np.median(before[:, 1])
                attack_gain = np.mean(after[:, 2]) - np.mean(before[:, 2])
                if bass_gain >= 5 and attack_gain >= 0.75 and np.mean(after[:, 2]) >= 1.5:
                    candidates.append((bass_gain + attack_gain, idx))
            if candidates:
                idx = max(candidates)[1]
                cue.update(time=float(beat_data[idx, 0]), kind="drop", label="Possible drop", source="model+dsp")
        moments.append(cue)
    return moments


def _drop_cues(rhythm, classifier):
    """Classify abrupt changes that are sustained, including comparable section textures."""
    frames = np.asarray(rhythm, dtype=np.float64)
    candidates = []
    for index in range(CONTEXT_SECONDS, len(frames) - CONTEXT_SECONDS + 1):
        before = np.median(frames[index - 3:index, 1:], axis=0)
        bass, attack, pulse = np.median(frames[index:index + 3, 1:], axis=0) - before
        impact = frames[index, 1] - before[0]
        step = frames[index, 1] - frames[index - 1, 1]
        if bass < 2 or impact < 1.8 or step < max(3.5, .38*bass):
            continue
        if abs(attack) < .45 and abs(pulse) < 1.5:
            continue
        timestamp = frames[index, 0]
        feature = drop_features(frames, timestamp)
        if feature is not None:
            score = float(classifier.predict(feature))
            if score >= classifier.threshold:
                candidates.append((score + .02 * min(step, 10), score, float(timestamp)))
    cues = []
    for _, score, timestamp in sorted(candidates, reverse=True):
        if all(abs(cue["time"] - timestamp) >= 8 for cue in cues):
            cues.append({"time": timestamp, "kind": "drop", "label": "Possible drop",
                         "source": "drop-model+dsp", "model_score": round(score, 3)})
    return cues


def _with_learned_cues(baseline, model, times, features):
    predicted = model.cues(times, features)
    fallback = [cue for cue in baseline if cue["kind"] not in CUE_LABELS
                or np.min(np.abs(times - cue["time"])) > STEP_SECONDS]
    drop_times = [cue["time"] for cue in predicted if cue["kind"] == "drop"]
    fallback = [cue for cue in fallback if cue["kind"] != "section"
                or all(abs(cue["time"] - timestamp) > 2. for timestamp in drop_times)]
    return sorted([*fallback, *predicted], key=lambda cue: cue["time"])


def _sections(cues, duration):
    boundaries = [cue for cue in cues if cue["kind"] in ("section", "drop") and 0 < cue["time"] < duration]
    if not boundaries:
        return []
    sections = []
    for current, following in zip([None, *boundaries], [*boundaries, None]):
        kind = current["kind"] if current else "section"
        sections.append({
            "start": current["time"] if current else 0.,
            "end": following["time"] if following else duration,
            "label": "Possible drop" if kind == "drop" else f"Section {len(sections)+1}",
            "source": current["source"] if current else "model",
        })
    return sections


def _cues(levels, voices, sound, rhythm, classifier=None):
    cues = _section_cues(sound, rhythm, allow_heuristic_drop=classifier is None)
    if classifier is not None:
        drops = _drop_cues(rhythm, classifier)
        cues = [cue for cue in cues if all(abs(cue["time"] - drop["time"]) > 2 for drop in drops)]
        cues.extend(drops)
    changes = np.zeros(len(levels))
    for i in range(4, len(levels) - 3):
        changes[i] = np.mean(levels[i:i + 4]) - np.mean(levels[i - 4:i])
    for i in signal.find_peaks(abs(changes), height=0.12, distance=8)[0]:
        if any(abs(c["time"] - i) <= 2 for c in cues):
            continue
        label = "Energy lift" if changes[i] > 0 else "Energy dip"
        cues.append({"time": float(i), "kind": "energy", "label": label, "source": "dsp"})
    for i in range(2, len(voices) - 1):
        t, probability = voices[i]
        if (voices[i-2][1] < 0.40 and voices[i-1][1] < 0.55 and
                probability >= 0.65 and voices[i+1][1] >= 0.65 and voices[i+1][0] - voices[i-2][0] < 4.5):
            cues.append({"time": round(t, 2), "kind": "vocal", "label": "Likely vocal entry", "source": "model"})
    return sorted(cues, key=lambda cue: cue["time"])
