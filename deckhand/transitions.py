"""On-device pairwise learning from a DJ's choices between library tracks."""

import argparse
from dataclasses import dataclass
from itertools import combinations
import json
from pathlib import Path
import re
import secrets
import sqlite3
import time

import numpy as np
from scipy import optimize, special

from .library import canonical, rank_evidence, song_key, transition_evidence


FEATURES = ("sound", "tempo", "energy", "key", "mood")
MIN_CHOICES = 6
MIN_ANCHORS = 2
MAX_TRAINING_CHOICES = 2048
PAIR_LIFETIME = 180
MAX_PENDING = 128


def feature_vector(evidence):
    return np.array([evidence[name][1] - .5 if name in evidence else 0. for name in FEATURES])


def recording_group(track):
    """Group common remix/edit suffixes for a held-out recording split."""
    artist, title = track.get("artist") or "", track["title"]
    prefix, separator, suffix = title.partition(" - ")
    if separator and canonical(prefix) == canonical(artist):
        title = suffix
    base = re.split(r"\s+[\[(]", title, maxsplit=1)[0]
    return song_key({"artist": artist, "title": base})


def fit_adjustment(rows):
    """Fit a regularized logistic correction to the current heuristic ranking."""
    deltas = np.asarray([json.loads(row["feature_delta"]) for row in rows])
    baseline = np.asarray([row["baseline_margin"] for row in rows])
    regularization = .08

    def objective(weights):
        margins = baseline + deltas @ weights
        loss = np.logaddexp(0, -margins).mean() + .5 * regularization * (weights @ weights)
        gradient = -(deltas.T @ special.expit(-margins)) / len(deltas) + regularization * weights
        return loss, gradient

    fit = optimize.minimize(objective, np.zeros(len(FEATURES)), method="L-BFGS-B", jac=True)
    if not fit.success or not np.isfinite(fit.x).all():
        return None
    return fit.x


def enough_choices(rows):
    return len(rows) >= MIN_CHOICES and len({row["anchor_group"] for row in rows}) >= MIN_ANCHORS


@dataclass(frozen=True)
class Comparison:
    anchor: str
    group: str
    direction: str
    ids: tuple[str, str]
    delta: tuple[float, ...]
    baseline: float
    expires: float


class TransitionLearning:
    def __init__(self, store):
        self.store = store
        self.pending = {}
        store.write("""CREATE TABLE IF NOT EXISTS transition_choices (
            id INTEGER PRIMARY KEY,
            anchor TEXT NOT NULL,
            anchor_group TEXT NOT NULL,
            direction TEXT NOT NULL,
            first_id TEXT NOT NULL,
            second_id TEXT NOT NULL,
            chosen_id TEXT NOT NULL,
            feature_delta TEXT NOT NULL,
            baseline_margin REAL NOT NULL,
            chosen_at REAL NOT NULL,
            UNIQUE(anchor, direction, first_id, second_id)
        )""")
        self.refit()

    def refit(self):
        row, = self.store.rows("SELECT COUNT(*) AS choices, COUNT(DISTINCT anchor_group) AS anchors "
                               "FROM transition_choices")
        self.choices, self.anchors = row["choices"], row["anchors"]
        rows = self.store.rows("SELECT anchor_group, feature_delta, baseline_margin FROM transition_choices "
                               "ORDER BY id DESC LIMIT ?", (MAX_TRAINING_CHOICES,))
        self.weights = fit_adjustment(rows) if enough_choices(rows) else None

    def status(self):
        return {"choices": self.choices, "anchors": self.anchors, "active": self.weights is not None,
                "min_choices": MIN_CHOICES, "min_anchors": MIN_ANCHORS}

    def adjustment(self, evidence):
        if self.weights is None:
            return 0.
        return float(self.weights @ feature_vector(evidence))

    def offer(self, anchor, context, direction, tracks):
        anchor_key = song_key(anchor)
        eligible = {}
        for track in tracks:
            if song_key(track) == anchor_key:
                continue
            evidence = transition_evidence(context, track, direction)
            baseline, _ = rank_evidence(evidence)
            eligible[track["id"]] = (feature_vector(evidence), baseline)
        if len(eligible) < 2:
            raise ValueError("Choose an energy direction with at least two available library tracks.")

        used = {(row["first_id"], row["second_id"]) for row in self.store.rows(
            "SELECT first_id, second_id FROM transition_choices WHERE anchor=? AND direction=?",
            (anchor_key, direction))}
        now = time.monotonic()
        self.pending = {token: pair for token, pair in self.pending.items() if pair.expires > now}
        used.update(pair.ids for pair in self.pending.values()
                    if pair.anchor == anchor_key and pair.direction == direction)
        for ids in combinations(sorted(eligible), 2):
            if ids in used:
                continue
            first, second = (eligible[ident] for ident in ids)
            delta = first[0] - second[0]
            if np.linalg.norm(delta) < 1e-6:
                continue
            token = secrets.token_urlsafe(18)
            if len(self.pending) >= MAX_PENDING:
                self.pending.pop(next(iter(self.pending)))
            self.pending[token] = Comparison(anchor_key, recording_group(anchor), direction, ids,
                                             tuple(delta), first[1] - second[1], now + PAIR_LIFETIME)
            return token, ids if secrets.randbelow(2) == 0 else ids[::-1]
        raise ValueError("There are no new comparisons in this energy direction. Try another track or direction.")

    def choose(self, token, chosen_id, anchor, direction):
        comparison = self.pending.get(token)
        if (comparison is None or comparison.expires <= time.monotonic()
                or not anchor or comparison.anchor != song_key(anchor) or comparison.direction != direction):
            self.pending.pop(token, None)
            raise ValueError("This comparison expired or playback changed. Open a new comparison.")
        if chosen_id not in comparison.ids:
            raise ValueError("Choose one of the two tracks in this comparison.")
        sign = 1 if chosen_id == comparison.ids[0] else -1
        saved = self.store.write("INSERT OR IGNORE INTO transition_choices "
                                 "(anchor, anchor_group, direction, first_id, second_id, chosen_id, "
                                 "feature_delta, baseline_margin, chosen_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                                 (comparison.anchor, comparison.group, comparison.direction, *comparison.ids,
                                  chosen_id, json.dumps([sign * v for v in comparison.delta]),
                                  sign * comparison.baseline, time.time()))
        self.pending.pop(token, None)
        if saved.rowcount == 0:
            raise ValueError("This pair was already recorded. Open a new comparison.")
        self.refit()
        return self.status()


def evaluate_choices(rows):
    """Compare pair-choice accuracy in folds that keep each anchor recording together."""
    groups = sorted({row["anchor_group"] for row in rows})
    summary = {"choices": len(rows), "anchors": len(groups), "evaluated": 0}
    if len(groups) <= MIN_ANCHORS:
        return {**summary, "status": "Collect comparisons across at least three anchor recordings."}
    n_folds = min(5, len(groups))
    baseline_correct = learned_correct = 0.
    for index in range(n_folds):
        held_out = set(groups[index::n_folds])
        train = [row for row in rows if row["anchor_group"] not in held_out]
        weights = fit_adjustment(train) if enough_choices(train) else None
        if weights is None:
            continue
        for row in rows:
            if row["anchor_group"] not in held_out:
                continue
            baseline = row["baseline_margin"]
            learned = baseline + np.dot(weights, json.loads(row["feature_delta"]))
            baseline_correct += float(baseline > 0) + .5 * float(baseline == 0)
            learned_correct += float(learned > 0) + .5 * float(learned == 0)
            summary["evaluated"] += 1
    if not summary["evaluated"]:
        return {**summary, "status": "Collect more choices so each training fold can learn."}
    return {**summary, "baseline_accuracy": baseline_correct / summary["evaluated"],
            "learned_accuracy": learned_correct / summary["evaluated"]}


def main():
    parser = argparse.ArgumentParser(description="Evaluate saved transition choices with held-out anchors.")
    parser.add_argument("database", type=Path, help="Path to the Deckhand SQLite database")
    args = parser.parse_args()
    with sqlite3.connect(args.database.resolve().as_uri() + "?mode=ro", uri=True) as db:
        db.row_factory = sqlite3.Row
        exists = db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='transition_choices'").fetchone()
        rows = db.execute("SELECT anchor_group, feature_delta, baseline_margin FROM transition_choices "
                          "ORDER BY id DESC LIMIT ?", (MAX_TRAINING_CHOICES,)).fetchall() if exists else []
    print(json.dumps(evaluate_choices(rows), indent=2))


if __name__ == "__main__":
    main()
