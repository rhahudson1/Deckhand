"""Train and run drop and vocal-entry classifiers over temporal audio features."""

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy import optimize, special


MODEL_FILENAME = "cue-model.json"
CUE_LABELS = {"drop": "Possible drop", "vocal": "Likely vocal entry"}
LAYOUT = "effnet-temporal-v1"
EMBEDDING_SIZE = 1280
CONTEXT_SECONDS = 4
STEP_SECONDS = .5
EVENT_TOLERANCE = 1.
POSITIVE_WINDOW = .5
NEGATIVE_WINDOW = 2.
FEATURE_COUNT = 2 * EMBEDDING_SIZE + 19


def _means(times, data, edges):
    bounds = np.searchsorted(times, edges)
    counts = np.diff(bounds, axis=1)
    totals = np.vstack((np.zeros((1, data.shape[1]), dtype=np.float32),
                        np.cumsum(data, axis=0, dtype=np.float32)))
    means = (totals[bounds[:, 1:]] - totals[bounds[:, :-1]]) / np.maximum(counts[..., None], 1)
    return means.astype(np.float32), np.all(counts > 0, axis=1)


def _unit(vectors):
    return vectors / np.maximum(np.linalg.norm(vectors, axis=-1, keepdims=True), 1.e-8)


def cue_feature_timeline(sound, voices, rhythm, duration):
    """Represent the sound before and after each candidate time on a half-second grid."""
    empty = (np.empty(0), np.empty((0, FEATURE_COUNT), dtype=np.float32))
    if len(sound) < 8 or len(sound) != len(voices) or len(rhythm) < 8:
        return empty
    times = np.asarray([t for t, _ in sound])
    embeddings = np.asarray([v for _, v in sound], dtype=np.float32)
    vocal = np.asarray(voices, dtype=np.float32)
    rhythm = np.asarray(rhythm, dtype=np.float32)
    if (embeddings.shape != (len(times), EMBEDDING_SIZE) or not np.isfinite(embeddings).all()
            or not np.isfinite(vocal).all() or not np.isfinite(rhythm).all()
            or not np.allclose(vocal[:, 0], times)):
        return empty
    candidates = np.arange(CONTEXT_SECONDS, duration - CONTEXT_SECONDS, STEP_SECONDS)
    if not len(candidates):
        return empty
    edges = candidates[:, None] + np.arange(-CONTEXT_SECONDS, CONTEXT_SECONDS + 1, 2)
    averaged, sound_present = _means(times, _unit(embeddings), edges)
    vocal, voice_present = _means(times, vocal[:, 1:], edges)
    dynamics, rhythm_present = _means(rhythm[:, 0], rhythm[:, 1:], edges)
    keep = sound_present & voice_present & rhythm_present
    vectors, vocal, dynamics = _unit(averaged[keep]), vocal[keep, :, 0], dynamics[keep]
    sound_changes = (vectors[:, 2] - vectors[:, 1], vectors[:, 3] - vectors[:, 0])
    similarities = np.einsum("nki,nki->nk", vectors[:, 1:], vectors[:, :-1])
    vocal_changes = np.diff(vocal, axis=1)
    rhythm_changes = np.diff(dynamics, axis=1).reshape((-1, 9))
    design = np.column_stack((*sound_changes, similarities, vocal, vocal_changes, rhythm_changes))
    return candidates[keep], np.ascontiguousarray(design, dtype=np.float32)


@dataclass(frozen=True)
class CueModel:
    mean: np.ndarray
    scale: np.ndarray
    weights: np.ndarray
    intercept: np.ndarray
    label_source: str
    version: str = "in-memory"

    @classmethod
    def load(cls, path):
        raw = Path(path).read_bytes()
        payload = json.loads(raw)
        if payload["layout"] != LAYOUT or payload["classes"] != list(CUE_LABELS):
            raise ValueError("Incompatible temporal cue model")
        arrays = tuple(np.asarray(payload[key], dtype=np.float32)
                       for key in ("mean", "scale", "weights", "intercept"))
        shapes = ((FEATURE_COUNT,), (FEATURE_COUNT,), (FEATURE_COUNT, len(CUE_LABELS)), (len(CUE_LABELS),))
        if any(a.shape != shape or not np.isfinite(a).all() for a, shape in zip(arrays, shapes)):
            raise ValueError("Invalid temporal cue model weights")
        if np.any(arrays[1] <= 0):
            raise ValueError("Invalid temporal cue model normalization")
        return cls(*arrays, str(payload["label_source"]), hashlib.sha256(raw).hexdigest()[:12])

    def as_dict(self):
        values = {key: getattr(self, key).tolist() for key in ("mean", "scale", "weights", "intercept")}
        return {"layout": LAYOUT, "classes": list(CUE_LABELS), "label_source": self.label_source, **values}

    def predict(self, design):
        normalized = np.clip((design - self.mean) / self.scale, -6., 6.)
        return special.expit(normalized @ self.weights + self.intercept)

    def cues(self, times, design):
        results = []
        for (kind, label), scores in zip(CUE_LABELS.items(), self.predict(design).T):
            separation = 8. if kind == "drop" else 5.
            accepted = []
            for index in np.argsort(-scores, kind="stable"):
                score = float(scores[index])
                if score < .5:
                    break
                timestamp = float(times[index])
                if all(abs(timestamp - previous) >= separation for previous in accepted):
                    accepted.append(timestamp)
                    results.append({"time": round(timestamp, 2), "kind": kind, "label": label,
                                    "source": "cue-model", "model_score": round(score, 3)})
        return sorted(results, key=lambda cue: cue["time"])


def event_targets(times, events):
    """Label close windows and leave ambiguous windows unscored for training."""
    if not events:
        return np.zeros(len(times), dtype=np.int8)
    distance = np.min(np.abs(times[:, None] - np.asarray(events)), axis=1)
    return np.where(distance <= POSITIVE_WINDOW, 1, np.where(distance >= NEGATIVE_WINDOW, 0, -1))


def fit_cue_model(design, targets, label_source):
    x = np.asarray(design, dtype=np.float64)
    y = np.asarray(targets, dtype=np.int8)
    if (x.ndim != 2 or x.shape[1] != FEATURE_COUNT or y.shape != (len(x), len(CUE_LABELS))
            or not len(x) or not np.isfinite(x).all() or not np.isin(y, (-1, 0, 1)).all()):
        raise ValueError("Invalid cue training data")
    mean = x.mean(axis=0)
    scale = np.maximum(x.std(axis=0), .04)
    normalized = np.clip((x - mean) / scale, -6., 6.)
    weights, intercepts = [], []
    for index, kind in enumerate(CUE_LABELS):
        known = y[:, index] >= 0
        samples, labels = normalized[known], y[known, index]
        positive, negative = labels.sum(), len(labels) - labels.sum()
        if min(positive, negative) < 2:
            raise ValueError(f"Need more annotated {kind} events and non-events in the training recordings")
        balance = np.where(labels == 1, .5 / positive, .5 / negative)

        def objective(parameters):
            vector, bias = parameters[:-1], parameters[-1]
            scores = samples @ vector + bias
            error = (special.expit(scores) - labels) * balance
            ridge = .04 * vector
            loss = balance @ (np.logaddexp(0., scores) - labels * scores) + .5 * vector @ ridge
            return loss, np.r_[samples.T @ error + ridge, error.sum()]

        fitted = optimize.minimize(objective, np.zeros(FEATURE_COUNT + 1), method="L-BFGS-B", jac=True)
        if not fitted.success:
            raise ValueError(f"Could not fit {kind} cue weights: {fitted.message}")
        weights.append(fitted.x[:-1])
        intercepts.append(fitted.x[-1])
    return CueModel(mean.astype(np.float32), scale.astype(np.float32), np.stack(weights, axis=1).astype(np.float32),
                    np.asarray(intercepts, dtype=np.float32), str(label_source))
