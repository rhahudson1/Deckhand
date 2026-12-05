"""Small supervised classifier for a drop at an arrangement boundary."""

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
from scipy import optimize, special


CONTEXT_SECONDS = 7
FEATURES = (
    "bass_step", "bass_over_buildup", "bass_sustained", "bass_impact",
    "attack_step", "attack_over_buildup", "attack_sustained", "attack_impact",
    "pulse_step", "pulse_over_buildup", "pulse_sustained", "pulse_impact", "pulse_after",
)


def drop_features(rhythm, time):
    """Compare sustained beat textures before and after this timestamp."""
    frames = np.asarray(rhythm, dtype=np.float64)
    if frames.ndim != 2 or frames.shape[1] != 4:
        return None
    center = int(np.searchsorted(frames[:, 0], time))
    if center < CONTEXT_SECONDS or center + CONTEXT_SECONDS > len(frames):
        return None
    context = frames[center - CONTEXT_SECONDS:center + CONTEXT_SECONDS]
    if context[0, 0] < time - 8 or context[-1, 0] > time + 8:
        return None
    if not np.isfinite(context).all() or np.max(np.diff(context[:, 0])) > 1.1:
        return None
    previous, incoming = np.split(context[:, 1:], 2)
    earlier = np.median(previous[:4], axis=0)
    before = np.median(previous[-3:], axis=0)
    after = np.median(incoming[:3], axis=0)
    tail = np.median(incoming[3:], axis=0)
    changes = np.column_stack((after - before, after - earlier, tail - before, incoming[0] - before))
    return np.r_[changes.ravel(), after[2]]


@dataclass(frozen=True)
class DropClassifier:
    mean: np.ndarray
    scale: np.ndarray
    weights: np.ndarray
    intercept: float
    threshold: float
    training: str

    @classmethod
    def load(cls, path):
        document = json.loads(Path(path).read_text(encoding="utf-8"))
        if document["features"] != list(FEATURES):
            raise ValueError("Drop classifier has an incompatible feature layout")
        values = [np.asarray(document[key], dtype=np.float64) for key in ("mean", "scale", "weights")]
        if any(value.shape != (len(FEATURES),) or not np.isfinite(value).all() for value in values):
            raise ValueError("Drop classifier weights have an unexpected shape or value")
        intercept, threshold = float(document["intercept"]), float(document["threshold"])
        if np.any(values[1] <= 0) or not np.isfinite(intercept) or not 0 < threshold < 1:
            raise ValueError("Invalid drop classifier normalization")
        return cls(*values, intercept, threshold, str(document["training"]))

    def predict(self, features):
        normalized = np.clip((features - self.mean) / self.scale, -6, 6)
        return special.expit(normalized @ self.weights + self.intercept)

    def as_dict(self):
        return {
            "features": list(FEATURES), "mean": self.mean.round(8).tolist(), "scale": self.scale.round(8).tolist(),
            "weights": self.weights.round(8).tolist(), "intercept": round(self.intercept, 8),
            "threshold": self.threshold, "training": self.training,
        }


def fit_drop_classifier(features, labels, training):
    """Fit a regularized logistic head and balance the positive and negative classes."""
    samples = np.asarray(features, dtype=np.float64)
    target = np.asarray(labels, dtype=np.float64)
    if samples.shape != (len(target), len(FEATURES)) or not np.isfinite(samples).all():
        raise ValueError("Invalid drop training examples")
    if set(target) != {0., 1.} or min(np.count_nonzero(target), np.count_nonzero(target == 0)) < 8:
        raise ValueError("Provide at least eight positive and eight negative drop examples")
    mean, scale = samples.mean(axis=0), np.maximum(samples.std(axis=0), 0.1)
    normalized = np.clip((samples - mean) / scale, -6, 6)
    design = np.column_stack((normalized, np.ones(len(samples))))
    balance = np.where(target > 0, .5 / target.sum(), .5 / (1 - target).sum())

    def objective(parameters):
        estimate = design @ parameters
        regularized = .025 * parameters.copy()
        regularized[-1] = 0
        loss = balance @ (np.logaddexp(0, estimate) - target * estimate)
        gradient = design.T @ (balance * (special.expit(estimate) - target))
        return loss + .5 * parameters @ regularized, gradient + regularized

    solution = optimize.minimize(objective, np.zeros(design.shape[1]), method="L-BFGS-B", jac=True)
    if not solution.success:
        raise ValueError(f"Drop training failed: {solution.message}")
    return DropClassifier(mean, scale, solution.x[:-1], solution.x[-1], .72, training)
